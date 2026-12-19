use anyhow::{Result, bail};
use base64::Engine as _;
use base64::engine::general_purpose::STANDARD;
use sha1::{Digest, Sha1};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WsOpcode {
    Continuation,
    Text,
    Binary,
    Close,
    Ping,
    Pong,
}

impl WsOpcode {
    fn from_u8(code: u8) -> Result<Self> {
        match code & 0x0F {
            0x0 => Ok(Self::Continuation),
            0x1 => Ok(Self::Text),
            0x2 => Ok(Self::Binary),
            0x8 => Ok(Self::Close),
            0x9 => Ok(Self::Ping),
            0xA => Ok(Self::Pong),
            other => bail!("unsupported WebSocket opcode 0x{other:x}"),
        }
    }

    const fn as_u8(self) -> u8 {
        match self {
            Self::Continuation => 0x0,
            Self::Text => 0x1,
            Self::Binary => 0x2,
            Self::Close => 0x8,
            Self::Ping => 0x9,
            Self::Pong => 0xA,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WsFrame {
    pub fin: bool,
    pub opcode: WsOpcode,
    pub payload: Vec<u8>,
}

pub const MAX_WS_FRAME_BYTES: usize = 16 * 1024 * 1024;
const WS_GUID: &str = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11";

pub fn derive_ws_accept_key(client_key: &str) -> String {
    let mut h = Sha1::new();
    h.update(client_key.trim().as_bytes());
    h.update(WS_GUID.as_bytes());
    STANDARD.encode(h.finalize())
}

pub fn decode_client_frame(buf: &[u8]) -> Result<(WsFrame, usize)> {
    if buf.len() < 2 {
        bail!("incomplete WebSocket frame header");
    }
    if (buf[0] & 0x70) != 0 {
        bail!("protocol error: non-zero RSV bits in WebSocket frame");
    }
    let fin = (buf[0] & 0x80) != 0;
    let opcode = WsOpcode::from_u8(buf[0] & 0x0F)?;
    let masked = (buf[1] & 0x80) != 0;
    let len_code = (buf[1] & 0x7F) as usize;

    let (payload_len, mut pos) = match len_code {
        0..=125 => (len_code, 2usize),
        126 => {
            if buf.len() < 4 {
                bail!("incomplete 16-bit WebSocket length");
            }
            (u16::from_be_bytes([buf[2], buf[3]]) as usize, 4usize)
        }
        127 => {
            if buf.len() < 10 {
                bail!("incomplete 64-bit WebSocket length");
            }
            let raw_n = u64::from_be_bytes(buf[2..10].try_into().unwrap());
            if raw_n > MAX_WS_FRAME_BYTES as u64 {
                bail!("frame too large: {raw_n} exceeds {MAX_WS_FRAME_BYTES}");
            }
            (raw_n as usize, 10usize)
        }
        _ => unreachable!(),
    };
    if payload_len > MAX_WS_FRAME_BYTES {
        bail!("frame too large: {payload_len} exceeds {MAX_WS_FRAME_BYTES}");
    }
    let mask_key = if masked {
        if buf.len() < pos + 4 {
            bail!("incomplete WebSocket mask key");
        }
        let k = [buf[pos], buf[pos + 1], buf[pos + 2], buf[pos + 3]];
        pos += 4;
        Some(k)
    } else {
        None
    };
    let total_len = pos
        .checked_add(payload_len)
        .ok_or_else(|| anyhow::anyhow!("frame too large: length overflow"))?;
    if buf.len() < total_len {
        bail!("incomplete WebSocket payload");
    }
    let mut payload = buf[pos..total_len].to_vec();
    if let Some(mask) = mask_key {
        for (i, b) in payload.iter_mut().enumerate() {
            *b ^= mask[i & 3];
        }
    }
    Ok((
        WsFrame {
            fin,
            opcode,
            payload,
        },
        total_len,
    ))
}

pub fn encode_server_frame(opcode: WsOpcode, payload: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(payload.len() + 10);
    out.push(0x80 | opcode.as_u8());
    let len = payload.len();
    if len <= 125 {
        out.push(len as u8);
    } else if len <= u16::MAX as usize {
        out.push(126);
        out.extend_from_slice(&(len as u16).to_be_bytes());
    } else {
        out.push(127);
        out.extend_from_slice(&(len as u64).to_be_bytes());
    }
    out.extend_from_slice(payload);
    out
}

pub fn encode_server_text_frame(text: &str) -> Vec<u8> {
    encode_server_frame(WsOpcode::Text, text.as_bytes())
}

pub fn encode_ws_close_code(code: u16) -> Vec<u8> {
    encode_server_frame(WsOpcode::Close, &code.to_be_bytes())
}
