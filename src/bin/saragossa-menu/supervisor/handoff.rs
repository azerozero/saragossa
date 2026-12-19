//! Receive an authenticated connection and its framed request from serve.

use crate::admin_protocol::MAX_MENU;
use rustix::net::{recvmsg, RecvAncillaryBuffer, RecvAncillaryMessage, RecvFlags};
use std::io;
use std::io::{IoSliceMut, Read};
use std::os::unix::net::UnixStream;

pub(crate) fn receive(pipe: &mut UnixStream) -> io::Result<(UnixStream, Vec<u8>)> {
    let invalid = || io::Error::other("Invalid menu handoff");
    let mut space = [std::mem::MaybeUninit::uninit(); rustix::cmsg_space!(ScmRights(1))];
    let mut control = RecvAncillaryBuffer::new(&mut space);
    let mut size = [0; 4];
    let received = recvmsg(
        &*pipe,
        &mut [IoSliceMut::new(&mut size)],
        &mut control,
        RecvFlags::empty(),
    )?;
    let Some(RecvAncillaryMessage::ScmRights(mut fds)) = control.drain().next() else {
        return Err(invalid());
    };
    let fd = fds.next().ok_or_else(invalid)?;
    rustix::io::fcntl_setfd(&fd, rustix::io::FdFlags::CLOEXEC)?;
    let peer = UnixStream::from(fd);
    crate::admin_peer::require_same_user(&peer)?;
    pipe.read_exact(&mut size[received.bytes..])?;
    let len = u32::from_be_bytes(size) as usize;
    if len > MAX_MENU {
        return Err(invalid());
    }
    let mut body = vec![0; len];
    pipe.read_exact(&mut body)?;
    Ok((peer, body))
}
