//! Check kernel credentials on the connected socket before exchanging admin data.

use std::io;
use std::os::fd::AsRawFd;
use std::os::unix::net::UnixStream;

#[expect(unsafe_code, reason = "read the process effective UID")]
pub(crate) fn require_same_user(stream: &UnixStream) -> io::Result<()> {
    // SAFETY: geteuid takes no arguments and returns a value.
    let uid = unsafe { libc::geteuid() };
    check_uid(peer_uid(stream.as_raw_fd()), uid)
}

fn check_uid(peer: io::Result<libc::uid_t>, uid: libc::uid_t) -> io::Result<()> {
    if peer? != uid {
        return Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            "admin socket peer belongs to another user",
        ));
    }
    Ok(())
}

#[cfg(target_vendor = "apple")]
#[expect(unsafe_code, reason = "query the Unix socket peer with getpeereid")]
fn peer_uid(fd: libc::c_int) -> io::Result<libc::uid_t> {
    let (mut uid, mut gid) = (0, 0);
    // SAFETY: the stream stays open and both aligned outputs live through the call.
    if unsafe { libc::getpeereid(fd, &mut uid, &mut gid) } != 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(uid)
}

#[cfg(target_os = "linux")]
#[expect(unsafe_code, reason = "query the Unix socket peer with SO_PEERCRED")]
fn peer_uid(fd: libc::c_int) -> io::Result<libc::uid_t> {
    let mut cred = libc::ucred {
        pid: 0,
        uid: 0,
        gid: 0,
    };
    let size = size_of::<libc::ucred>() as libc::socklen_t;
    let mut len = size;
    // SAFETY: fd is borrowed from a live stream. The buffer is aligned and holds len bytes.
    let result = unsafe {
        libc::getsockopt(
            fd,
            libc::SOL_SOCKET,
            libc::SO_PEERCRED,
            std::ptr::from_mut(&mut cred).cast(),
            &mut len,
        )
    };
    if result != 0 {
        return Err(io::Error::last_os_error());
    }
    if len != size {
        return Err(io::Error::other("incomplete socket credentials"));
    }
    Ok(cred.uid)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn foreign_and_unavailable_credentials_are_refused() {
        assert!(check_uid(Ok(501), 501).is_ok());
        assert_eq!(
            check_uid(Ok(502), 501).expect_err("foreign UID").kind(),
            io::ErrorKind::PermissionDenied
        );
        assert!(check_uid(Err(io::Error::other("unknown peer")), 0).is_err());
    }
}
