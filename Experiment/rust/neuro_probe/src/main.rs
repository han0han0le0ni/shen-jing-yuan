// M8.7: .neuro 只读解析 PoC（仅标准库，不做任何写入）。
// 用法: neuro_probe <path>
// 退出码: 0 正常, 2 头部非法, 3 截断, 4 块表非法, 5 CRC 不符,
//         6 压缩块不支持, 7 IO 错误
use std::env;
use std::fs;
use std::process::exit;

const HEADER_SIZE: usize = 72;
const ENTRY_SIZE: usize = 48;

struct Header {
    format_version: u16,
    min_runner: u16,
    index_offset: u64,
    block_count: u32,
    digest: [u8; 8],
}

fn le16(b: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([b[off], b[off + 1]])
}
fn le32(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}
fn le64(b: &[u8], off: usize) -> u64 {
    let mut a = [0u8; 8];
    a.copy_from_slice(&b[off..off + 8]);
    u64::from_le_bytes(a)
}

fn make_crc_table() -> [u32; 256] {
    let mut t = [0u32; 256];
    for i in 0..256u32 {
        let mut c = i;
        for _ in 0..8 {
            c = if c & 1 != 0 { 0xEDB8_8320 ^ (c >> 1) } else { c >> 1 };
        }
        t[i as usize] = c;
    }
    t
}

fn crc32(table: &[u32; 256], seed: u32, data: &[u8]) -> u32 {
    let mut c = !seed;
    for &b in data {
        c = table[((c ^ b as u32) & 0xFF) as usize] ^ (c >> 8);
    }
    !c
}

fn fail(code: i32, msg: &str) -> ! {
    eprintln!("ERR {}", msg);
    exit(code);
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() != 2 {
        fail(2, "usage: neuro_probe <path>");
    }
    let data = match fs::read(&args[1]) {
        Ok(v) => v,
        Err(e) => fail(7, &format!("read: {}", e)),
    };
    if data.len() < HEADER_SIZE {
        fail(3, "truncated header");
    }

    // magic "NEURO\0\0\1", BOM=1, float=1
    let magic = [b'N', b'E', b'U', b'R', b'O', 0, 0, 1];
    if data[0..8] != magic {
        fail(2, "bad magic");
    }
    if data[8] != 1 {
        fail(2, "bad bom");
    }
    if data[9] != 1 {
        fail(2, "bad float format");
    }

    let h = Header {
        format_version: le16(&data, 10),
        min_runner: le16(&data, 12),
        index_offset: le64(&data, 56),
        block_count: le32(&data, 64),
        digest: {
            let mut d = [0u8; 8];
            d.copy_from_slice(&data[48..56]);
            d
        },
    };

    if le16(&data, 14) as usize != HEADER_SIZE {
        fail(2, "bad header size");
    }
    if h.block_count >= 9 {
        fail(2, "bad block count");
    }
    if h.index_offset < HEADER_SIZE as u64 {
        fail(2, "bad index offset");
    }
    let index_end = h.index_offset + (h.block_count as u64) * (ENTRY_SIZE as u64);
    if index_end > data.len() as u64 {
        fail(3, "truncated index");
    }

    let table = make_crc_table();
    let mut seen = [false; 10];
    println!(
        "OK format_version={} min_runner={} block_count={} index_offset={} size={} digest={:016x}",
        h.format_version,
        h.min_runner,
        h.block_count,
        h.index_offset,
        data.len(),
        u64::from_be_bytes(h.digest)
    );

    for i in 0..h.block_count as usize {
        let base = h.index_offset as usize + i * ENTRY_SIZE;
        let ty = le32(&data, base);
        let flags = le32(&data, base + 4);
        let off = le64(&data, base + 8);
        let comp = le64(&data, base + 16);
        let raw = le64(&data, base + 24);
        let count = le64(&data, base + 32);
        let elem = le32(&data, base + 40);
        let crc = le32(&data, base + 44);

        if ty == 0 || ty > 9 {
            fail(4, "bad block type");
        }
        if seen[ty as usize] {
            fail(4, "duplicate block type");
        }
        seen[ty as usize] = true;
        if off < index_end || comp > data.len() as u64 || off > data.len() as u64 - comp {
            fail(4, "bad block range");
        }
        if flags & 2 != 0 {
            fail(6, "unsupported compressed block");
        }
        if (ty == 3 || ty == 4 || ty == 5) && (flags & 1 == 0) {
            fail(4, "hot block missing HOT flag");
        }
        if count != 0 && elem != 0 {
            if count > u64::MAX / elem as u64 || raw != count * elem as u64 {
                fail(4, "raw_size != count*elem");
            }
        }
        if raw < comp {
            fail(4, "raw_size < comp_size");
        }
        let got = crc32(&table, 0, &data[off as usize..(off + comp) as usize]);
        if got != crc {
            fail(5, "crc mismatch");
        }
        println!(
            "BLK type={} flags={} offset={} comp={} raw={} count={} elem={} crc={:08x}",
            ty, flags, off, comp, raw, count, elem, got
        );
    }
}
