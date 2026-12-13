//! Opt-in projection fixes for specific game builds, independent of GS scaling.

use crate::{ElfImage, Ps2Machine};

// Data words only. Source: PCSX2/pcsx2_patches, [Widescreen 16:9] sections
// https://github.com/PCSX2/pcsx2_patches/tree/835dc05900b9d2360eaccda5f7d75e94ed1241a3/patches
// Keep the complete profile together. Instruction patches need JIT invalidation.
const HORIZONTAL: u32 = 0.75_f32.to_bits();

struct Profile {
    serial: &'static str,
    crc: u32,
    // Ascending addresses for streaming savestates.
    words: &'static [(usize, u32)],
}

const PROFILES: &[Profile] = &[
    // Need for Speed: Most Wanted (PeterDelta). Native HUD flag and camera.
    Profile {
        serial: "SLUS21267",
        crc: 0x270F8C03,
        words: &[(0x0054BA38, HORIZONTAL), (0x00AAFDD4, 1)],
    },
    Profile {
        serial: "SLES53557",
        crc: 0x692CBA8E,
        words: &[(0x0054BD38, HORIZONTAL), (0x00AAFD54, 1)],
    },
    Profile {
        serial: "SLES53559",
        crc: 0xCA2A1B04,
        words: &[(0x0054BD38, HORIZONTAL), (0x00AAF954, 1)],
    },
    Profile {
        serial: "SLES53857",
        crc: 0x805C3B3A,
        words: &[(0x0054BD38, HORIZONTAL), (0x00AAF954, 1)],
    },
    // Enthusia Professional Racing (No.47, El_Patas & PeterDelta).
    Profile {
        serial: "SLUS20967",
        crc: 0x81D233DC,
        words: &[(0x00383708, HORIZONTAL), (0x00383728, HORIZONTAL)],
    },
    Profile {
        serial: "SLPM65948",
        crc: 0x5637E95B,
        words: &[(0x00388D88, HORIZONTAL), (0x00388DA8, HORIZONTAL)],
    },
    Profile {
        serial: "SLES53125",
        crc: 0x5C63B5AC,
        words: &[(0x0038DCB8, HORIZONTAL), (0x0038DCD8, HORIZONTAL)],
    },
    // MotoGP 4 (Arapapa). Expand the draw limits along with the camera.
    Profile {
        serial: "SLUS21159",
        crc: 0xAF7BEB14,
        words: &[
            (0x0055C608, 0x43000000),
            (0x005624A4, HORIZONTAL),
            (0x00564718, 0x43000000),
            (0x005916F0, 0x40100000),
            (0x00596438, 0x43000000),
        ],
    },
    Profile {
        serial: "SLPS25561",
        crc: 0x558F078E,
        words: &[
            (0x005593B0, 0x43000000),
            (0x0055F24C, HORIZONTAL),
            (0x005614C8, 0x43000000),
            (0x0058E608, 0x40100000),
            (0x00593330, 0x43000000),
        ],
    },
    Profile {
        serial: "SCES52892",
        crc: 0x42021BC0,
        words: &[
            (0x00558AC8, 0x43000000),
            (0x0055E95C, HORIZONTAL),
            (0x00560BC8, 0x43000000),
            (0x0058DFA8, 0x40100000),
            (0x00592CB0, 0x43000000),
        ],
    },
];

pub(crate) struct Widescreen {
    profile: &'static Profile,
    entry: usize,
    signature: [u8; 64],
    originals: Vec<Option<[u8; 4]>>,
}

impl Ps2Machine {
    /// Restore only the words still owned by the active game profile.
    pub fn disable_widescreen(&mut self) {
        let Some(patch) = self.widescreen.take() else {
            return;
        };
        let ram = self.mem.ram_mut();
        if patch.loaded(ram) {
            for (&(addr, value), original) in patch.profile.words.iter().zip(patch.originals) {
                let word = &mut ram[addr..addr + 4];
                if let Some(bytes) = original
                    && word == value.to_le_bytes()
                {
                    word.copy_from_slice(&bytes);
                }
            }
        }
    }

    /// Call after mounting the disc. Returns its PCSX2 ELF checksum on a match.
    pub fn enable_widescreen(&mut self) -> Option<u32> {
        if let Some(patch) = &self.widescreen {
            return Some(patch.profile.crc);
        }
        let serial = &self.cdvd.disc_serial;
        if !PROFILES.iter().any(|p| p.serial == serial) {
            return None;
        }
        let (_, bytes) = self
            .loaded_iso
            .as_ref()?
            .extract_boot_elf_with(|_, lba, out| self.cdvd.read_mounted_sector(lba, out))
            .ok()?;
        // PCSX2 calls this a CRC, but computes an XOR of complete LE words.
        let (words, _) = bytes.as_chunks::<4>();
        let crc = words.iter().fold(0, |acc, &w| acc ^ u32::from_le_bytes(w));
        let profile = PROFILES
            .iter()
            .find(|p| p.serial == serial && p.crc == crc)?;
        let elf = ElfImage::parse(&bytes).ok()?;
        let entry = elf.entry_point as usize;
        let signature = elf.segments.iter().find_map(|s| {
            let delta = entry.checked_sub(s.vaddr as usize)?;
            let data = bytes.get(s.file_offset..)?.get(..s.file_size)?;
            data.get(delta..)?.get(..64)?.try_into().ok()
        })?;
        if signature == [0; 64]
            || entry > self.mem.ram().len() - 64
            || !profile.words.is_sorted_by(|a, b| a.0 + 4 <= b.0)
            || profile.words.last()?.0 > self.mem.ram().len() - 4
        {
            return None;
        }
        let mut patch = Widescreen {
            profile,
            entry,
            signature,
            originals: vec![None; profile.words.len()],
        };
        patch.apply(self.mem.ram_mut());
        self.widescreen = Some(patch);
        Some(crc)
    }

    // Stream the original words into the snapshot without copying 32 MiB of RAM.
    pub(crate) fn snapshot_ram(&self, mut emit: impl FnMut(&[u8])) {
        let ram = self.mem.ram();
        let mut start = 0;
        if let Some(patch) = &self.widescreen
            && patch.loaded(ram)
        {
            for (&(addr, value), original) in patch.profile.words.iter().zip(&patch.originals) {
                if let Some(bytes) = original
                    && ram[addr..addr + 4] == value.to_le_bytes()
                {
                    emit(&ram[start..addr]);
                    emit(bytes);
                    start = addr + 4;
                }
            }
        }
        emit(&ram[start..]);
    }
}

impl Widescreen {
    // The BIOS and other programs can use the same addresses during boot.
    fn loaded(&self, ram: &[u8]) -> bool {
        ram[self.entry..self.entry + 64] == self.signature
    }

    pub(crate) fn after_load(&mut self, ram: &mut [u8]) {
        self.originals.fill(None);
        self.apply(ram);
    }

    pub(crate) fn apply(&mut self, ram: &mut [u8]) {
        if !self.loaded(ram) {
            return;
        }
        for (&(addr, value), original) in self.profile.words.iter().zip(&mut self.originals) {
            let word = &mut ram[addr..addr + 4];
            let replacement = value.to_le_bytes();
            if word != replacement {
                *original = Some([word[0], word[1], word[2], word[3]]);
                word.copy_from_slice(&replacement);
            }
        }
    }
}
