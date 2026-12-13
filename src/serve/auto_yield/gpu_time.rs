//! In-process read of the per-client GPU time (`accumulatedGPUTime`) that
//! `ioreg -r -c AGXDeviceUserClient` prints: the `AGXDeviceUserClient`
//! children of each `IOAccelerator`, with their `IOUserClientCreator`
//! (`"pid N, name"`) and the sum of the `accumulatedGPUTime` entries of
//! their `AppUsage` array. Spawning `ioreg` cost about 10 ms of CPU
//! (240 M instructions) per sample; this read is a few registry lookups.

use super::ClientTimes;
use std::ffi::{c_char, c_void, CStr};

type CFTypeRef = *const c_void;

#[link(name = "IOKit", kind = "framework")]
unsafe extern "C" {
    fn IOServiceMatching(name: *const c_char) -> *mut c_void;
    fn IOServiceGetMatchingServices(main_port: u32, matching: *mut c_void, iter: *mut u32) -> i32;
    fn IOIteratorNext(iter: u32) -> u32;
    fn IORegistryEntryGetChildIterator(entry: u32, plane: *const c_char, iter: *mut u32) -> i32;
    fn IOObjectConformsTo(object: u32, class: *const c_char) -> u32;
    fn IORegistryEntryGetRegistryEntryID(entry: u32, id: *mut u64) -> i32;
    fn IORegistryEntryCreateCFProperty(
        entry: u32,
        key: CFTypeRef,
        allocator: CFTypeRef,
        options: u32,
    ) -> CFTypeRef;
    fn IOObjectRelease(object: u32) -> i32;
}

#[link(name = "CoreFoundation", kind = "framework")]
unsafe extern "C" {
    fn CFStringCreateWithCString(
        allocator: CFTypeRef,
        text: *const c_char,
        encoding: u32,
    ) -> CFTypeRef;
    fn CFStringGetCString(text: CFTypeRef, buffer: *mut c_char, size: isize, encoding: u32) -> u8;
    fn CFGetTypeID(object: CFTypeRef) -> usize;
    fn CFStringGetTypeID() -> usize;
    fn CFArrayGetTypeID() -> usize;
    fn CFDictionaryGetTypeID() -> usize;
    fn CFNumberGetTypeID() -> usize;
    fn CFArrayGetCount(array: CFTypeRef) -> isize;
    fn CFArrayGetValueAtIndex(array: CFTypeRef, index: isize) -> CFTypeRef;
    fn CFDictionaryGetValue(dictionary: CFTypeRef, key: CFTypeRef) -> CFTypeRef;
    fn CFNumberGetValue(number: CFTypeRef, kind: isize, value: *mut c_void) -> u8;
    fn CFRelease(object: CFTypeRef);
}

const UTF8: u32 = 0x0800_0100;
const SINT64: isize = 4;

/// Owned CoreFoundation object (Create rule), released on drop.
struct Cf(CFTypeRef);

impl Cf {
    fn string(text: &CStr) -> Option<Self> {
        // SAFETY: NUL-terminated static text, default allocator.
        let string = unsafe { CFStringCreateWithCString(std::ptr::null(), text.as_ptr(), UTF8) };
        (!string.is_null()).then(|| Self(string))
    }
}

impl Drop for Cf {
    fn drop(&mut self) {
        // SAFETY: non-null object owned by this value, released once.
        unsafe { CFRelease(self.0) };
    }
}

/// Owned IOKit object, released on drop.
struct Io(u32);

impl Drop for Io {
    fn drop(&mut self) {
        // SAFETY: non-zero object returned by IOKit and owned here, released once.
        unsafe { IOObjectRelease(self.0) };
    }
}

impl Io {
    /// Next object of an iterator, `None` at the end.
    fn next(&self) -> Option<Self> {
        // SAFETY: `self` is a live iterator.
        let object = unsafe { IOIteratorNext(self.0) };
        (object != 0).then(|| Self(object))
    }

    fn property(&self, key: &Cf) -> Option<Cf> {
        // SAFETY: live registry entry and CFString key; the result follows the
        // Create rule and is owned by the returned value.
        let value = unsafe { IORegistryEntryCreateCFProperty(self.0, key.0, std::ptr::null(), 0) };
        (!value.is_null()).then(|| Cf(value))
    }
}

/// `true` if `object` (borrowed, possibly null) has the CF type `type_id`.
fn has_type(object: CFTypeRef, type_id: usize) -> bool {
    // SAFETY: non-null CF object borrowed from a container kept alive by the caller.
    !object.is_null() && unsafe { CFGetTypeID(object) } == type_id
}

/// Pid in `"pid 123, name"`.
fn creator_pid(creator: &Cf) -> Option<u32> {
    // SAFETY: plain getter with no argument.
    if !has_type(creator.0, unsafe { CFStringGetTypeID() }) {
        return None;
    }
    let mut buffer = [0 as c_char; 128];
    // SAFETY: CFString checked above, buffer and its size match.
    let ok = unsafe { CFStringGetCString(creator.0, buffer.as_mut_ptr(), 128, UTF8) };
    if ok == 0 {
        return None;
    }
    // SAFETY: CFStringGetCString succeeded, so the buffer is NUL-terminated.
    let text = unsafe { CStr::from_ptr(buffer.as_ptr()) }.to_str().ok()?;
    let digits = text.strip_prefix("pid ")?;
    let end = digits
        .find(|c: char| !c.is_ascii_digit())
        .unwrap_or(digits.len());
    digits[..end].parse().ok()
}

/// Sum of the `accumulatedGPUTime` entries of an `AppUsage` array; `None`
/// without any counter.
fn usage_time(usage: &Cf, key: &Cf) -> Option<u64> {
    // SAFETY: plain getters with no argument.
    let (array, dictionary, number) = unsafe {
        (
            CFArrayGetTypeID(),
            CFDictionaryGetTypeID(),
            CFNumberGetTypeID(),
        )
    };
    if !has_type(usage.0, array) {
        return None;
    }
    let mut total = None;
    // SAFETY: CFArray checked above.
    for index in 0..unsafe { CFArrayGetCount(usage.0) } {
        // SAFETY: index within the count; borrowed value kept alive by `usage`.
        let entry = unsafe { CFArrayGetValueAtIndex(usage.0, index) };
        if !has_type(entry, dictionary) {
            continue;
        }
        // SAFETY: CFDictionary checked above, CFString key; borrowed value.
        let time = unsafe { CFDictionaryGetValue(entry, key.0) };
        if !has_type(time, number) {
            continue;
        }
        let mut value = 0_i64;
        // SAFETY: CFNumber checked above, output sized for kCFNumberSInt64Type.
        let ok = unsafe { CFNumberGetValue(time, SINT64, (&raw mut value).cast()) };
        if ok != 0 {
            let value = u64::try_from(value).unwrap_or(0);
            total = Some(total.unwrap_or(0_u64).saturating_add(value));
        }
    }
    total
}

/// Cumulative GPU time of every `AGXDeviceUserClient`; `None` if no client
/// is found (measure unavailable, not an idle GPU: WindowServer always has
/// one).
pub(super) fn snapshot() -> Option<ClientTimes> {
    let creator_key = Cf::string(c"IOUserClientCreator")?;
    let usage_key = Cf::string(c"AppUsage")?;
    let time_key = Cf::string(c"accumulatedGPUTime")?;
    let mut accelerators = 0;
    // SAFETY: static C name; the dictionary is consumed by the next call.
    let status = unsafe {
        let matching = IOServiceMatching(c"IOAccelerator".as_ptr());
        if matching.is_null() {
            return None;
        }
        IOServiceGetMatchingServices(0, matching, &mut accelerators)
    };
    if status != 0 || accelerators == 0 {
        return None;
    }
    let accelerators = Io(accelerators);
    let mut times = ClientTimes::new();
    while let Some(accelerator) = accelerators.next() {
        let mut children = 0;
        // SAFETY: live entry, static plane name, output iterator owned below.
        let status = unsafe {
            IORegistryEntryGetChildIterator(accelerator.0, c"IOService".as_ptr(), &mut children)
        };
        if status != 0 || children == 0 {
            continue;
        }
        let children = Io(children);
        while let Some(client) = children.next() {
            // SAFETY: live object, static class name.
            if unsafe { IOObjectConformsTo(client.0, c"AGXDeviceUserClient".as_ptr()) } == 0 {
                continue;
            }
            let mut id = 0;
            // SAFETY: live entry, output u64.
            if unsafe { IORegistryEntryGetRegistryEntryID(client.0, &mut id) } != 0 {
                continue;
            }
            let pid = client.property(&creator_key).and_then(|c| creator_pid(&c));
            let time = client
                .property(&usage_key)
                .and_then(|usage| usage_time(&usage, &time_key));
            if let (Some(pid), Some(time)) = (pid, time) {
                times.insert((pid, id), time);
            }
        }
    }
    (!times.is_empty()).then_some(times)
}
