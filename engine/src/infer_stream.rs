//! Shared transport for batched forward requests.
use std::io::{self, Read, Write};
use std::net::{SocketAddr, TcpStream};

pub(crate) enum InferStream {
    #[cfg(unix)]
    Local(std::os::unix::net::UnixStream),
    Tcp(TcpStream),
}

impl InferStream {
    pub fn connect(name: &str) -> io::Result<Self> {
        #[cfg(unix)]
        if !name.starts_with("tcp://") {
            return std::os::unix::net::UnixStream::connect(name).map(Self::Local);
        }
        let addr = name.strip_prefix("tcp://").unwrap_or(name);
        let addr: SocketAddr = addr.parse().map_err(|_| {
            io::Error::new(io::ErrorKind::InvalidInput, "expected tcp://127.0.0.1:PORT")
        })?;
        if !addr.ip().is_loopback() || addr.port() == 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "inference is local only",
            ));
        }
        let stream = TcpStream::connect(addr)?;
        stream.set_nodelay(true)?;
        Ok(Self::Tcp(stream))
    }
    pub fn try_clone(&self) -> io::Result<Self> {
        match self {
            #[cfg(unix)]
            Self::Local(s) => s.try_clone().map(Self::Local),
            Self::Tcp(s) => s.try_clone().map(Self::Tcp),
        }
    }
}

impl Read for InferStream {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        match self {
            #[cfg(unix)]
            Self::Local(s) => s.read(buf),
            Self::Tcp(s) => s.read(buf),
        }
    }
}

impl Write for InferStream {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        match self {
            #[cfg(unix)]
            Self::Local(s) => s.write(buf),
            Self::Tcp(s) => s.write(buf),
        }
    }
    fn flush(&mut self) -> io::Result<()> {
        match self {
            #[cfg(unix)]
            Self::Local(s) => s.flush(),
            Self::Tcp(s) => s.flush(),
        }
    }
}

#[test]
fn local_forward_is_duplex() {
    let server = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let mut reader =
        InferStream::connect(&format!("tcp://{}", server.local_addr().unwrap())).unwrap();
    let mut writer = reader.try_clone().unwrap();
    let (mut peer, _) = server.accept().unwrap();
    let mut b = [0; 4];
    writer.write_all(&123u32.to_le_bytes()).unwrap();
    peer.read_exact(&mut b).unwrap();
    assert_eq!(u32::from_le_bytes(b), 123);
    peer.write_all(b"done").unwrap();
    reader.read_exact(&mut b).unwrap();
    assert_eq!(&b, b"done");
    assert!(
        matches!(InferStream::connect("tcp://0.0.0.0:1"), Err(e) if e.kind()==io::ErrorKind::InvalidInput)
    );
}
