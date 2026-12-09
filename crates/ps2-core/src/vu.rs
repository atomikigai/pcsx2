//! PlayStation 2 Vector Units (VU0 & VU1): VLIW 64-bit SIMD micro-execution,
//! 4-lane FP32 vector math, `XGKICK` GIF Path 1 geometry submission, and EE COP2 macro mode.

#![forbid(unsafe_code)]

use ps2_gs::{GifFormat, GifTag, GsState};

pub const VU0_CODE_SIZE: usize = 4 * 1024;
pub const VU0_DATA_SIZE: usize = 4 * 1024;
pub const VU1_CODE_SIZE: usize = 16 * 1024;
pub const VU1_DATA_SIZE: usize = 16 * 1024;

/// Optional native JIT backend attached to a `VuUnit` (e.g. `ps2_jit::Vu1NativeJit`).
pub trait VuMicroExecutor: Send {
    /// Executes a microprogram starting at `start_pc` (8-byte VLIW index).
    /// Returns `true` if handled natively (including via per-op helpers), or `false`
    /// to fall back to the reference VLIW interpreter.
    fn run(
        &mut self,
        vu: &mut VuUnit,
        start_pc: u16,
        gs: Option<&mut GsState>,
        max_steps: u32,
    ) -> bool;
    fn invalidate(&mut self);
    fn stats_summary(&self) -> String {
        String::new()
    }
}

/// Single PS2 Vector Unit (`VU0` or `VU1`).
pub struct VuUnit {
    /// 32 × 128-bit FP32 4-lane vector registers (`vf[0] == [0.0, 0.0, 0.0, 1.0]` invariant).
    pub vf: [[f32; 4]; 32],
    /// 16 × 16-bit integer registers (`vi[0] == 0` invariant).
    pub vi: [u16; 16],
    pub acc: [f32; 4],
    pub q: f32,
    pub p: f32,
    pub q_pending: f32,
    pub q_delay: u8,
    pub p_pending: f32,
    pub p_delay: u8,
    pub i_reg: f32,
    pub r_reg: u32,
    pub clip_flags: u32,
    /// 4-cycle `CLIPw.xyz` hardware pipeline shift register (4 × 8-bit stages: bit 7 = valid,
    /// bits 0..5 = 6-bit clip flags). Stage 0 commits into `clip_flags` at the start of cycle T+4.
    pub clip_pipe: u32,
    pub mac_flags: u16,
    pub status_flags: u16,
    /// Latched VIF1 double-buffer base qword (`XTOP`) and vertex count (`XITOP`).
    pub xtop: u16,
    pub xitop: u16,

    /// Microcode PC in 8-byte VLIW instruction indices.
    pub pc: u16,
    pub running: bool,
    pub insns_executed: u64,
    pub xgkick_count: u64,
    pub code_gen: u64,
    pub prof_enabled: bool,
    pub prof_exec_ns: u64,
    pub prof_xgkick_ns: u64,

    code_mem: Box<[u8]>,
    data_mem: Box<[u8]>,
    jit_executor: Option<Box<dyn VuMicroExecutor>>,
}

impl VuUnit {
    pub fn new_vu0() -> Self {
        Self::with_sizes(VU0_CODE_SIZE, VU0_DATA_SIZE)
    }

    pub fn new_vu1() -> Self {
        Self::with_sizes(VU1_CODE_SIZE, VU1_DATA_SIZE)
    }

    fn with_sizes(code_size: usize, data_size: usize) -> Self {
        let mut vu = Self {
            vf: [[0.0; 4]; 32],
            vi: [0; 16],
            acc: [0.0; 4],
            q: 1.0,
            p: 0.0,
            q_pending: 1.0,
            q_delay: 0,
            p_pending: 0.0,
            p_delay: 0,
            i_reg: 0.0,
            r_reg: 0x3F80_0000,
            clip_flags: 0,
            clip_pipe: 0,
            mac_flags: 0,
            status_flags: 0,
            xtop: 0,
            xitop: 0,
            pc: 0,
            running: false,
            insns_executed: 0,
            xgkick_count: 0,
            code_gen: 0,
            prof_enabled: false,
            prof_exec_ns: 0,
            prof_xgkick_ns: 0,
            code_mem: vec![0u8; code_size].into_boxed_slice(),
            data_mem: vec![0u8; data_size].into_boxed_slice(),
            jit_executor: None,
        };
        vu.vf[0] = [0.0, 0.0, 0.0, 1.0];
        vu
    }

    pub fn reset(&mut self) {
        self.vf = [[0.0; 4]; 32];
        self.vf[0] = [0.0, 0.0, 0.0, 1.0];
        self.vi = [0; 16];
        self.acc = [0.0; 4];
        self.q = 1.0;
        self.p = 0.0;
        self.q_pending = 1.0;
        self.q_delay = 0;
        self.p_pending = 0.0;
        self.p_delay = 0;
        self.i_reg = 0.0;
        self.r_reg = 0x3F80_0000;
        self.clip_flags = 0;
        self.clip_pipe = 0;
        self.mac_flags = 0;
        self.status_flags = 0;
        self.xtop = 0;
        self.xitop = 0;
        self.pc = 0;
        self.running = false;
        self.insns_executed = 0;
        self.xgkick_count = 0;
        self.code_gen = self.code_gen.wrapping_add(1);
        self.code_mem.fill(0);
        self.data_mem.fill(0);
        if let Some(jit) = &mut self.jit_executor {
            jit.invalidate();
        }
    }

    /// Attaches (or clears) a native VU microcode JIT executor.
    pub fn set_jit_executor(&mut self, executor: Option<Box<dyn VuMicroExecutor>>) {
        self.jit_executor = executor;
    }

    /// Returns diagnostic stats from the attached native VU JIT executor, if any.
    pub fn jit_stats_summary(&self) -> Option<String> {
        self.jit_executor.as_ref().map(|j| j.stats_summary())
    }

    /// Writes one 32-bit word into VU code memory, bumping `code_gen` only if the bytes changed
    /// (avoids flushing the native VU1 JIT cache when games re-upload identical microprograms).
    #[inline]
    pub fn write_code_word(&mut self, byte_off: usize, word: u32) {
        let mask = self.code_mem.len() - 1;
        let off = byte_off & mask;
        if off + 4 <= self.code_mem.len() {
            let bytes = word.to_le_bytes();
            if self.code_mem[off..off + 4] != bytes {
                self.code_mem[off..off + 4].copy_from_slice(&bytes);
                self.code_gen = self.code_gen.wrapping_add(1);
            }
        }
    }

    #[inline]
    pub fn code_mem(&self) -> &[u8] {
        &self.code_mem
    }

    #[inline]
    pub fn code_mem_mut(&mut self) -> &mut [u8] {
        self.code_gen = self.code_gen.wrapping_add(1);
        &mut self.code_mem
    }

    #[inline]
    pub fn data_mem(&self) -> &[u8] {
        &self.data_mem
    }

    #[inline]
    pub fn data_mem_mut(&mut self) -> &mut [u8] {
        &mut self.data_mem
    }

    /// Reads a 128-bit qword from VU Data Memory (`qword_addr` in 16-byte units).
    #[inline]
    pub fn read_data_qword(&self, qword_addr: u16) -> u128 {
        let mask = self.data_mem.len() - 1;
        let off = ((qword_addr as usize) * 16) & mask;
        let mut arr = [0u8; 16];
        arr.copy_from_slice(&self.data_mem[off..off + 16]);
        u128::from_le_bytes(arr)
    }

    /// Writes a 128-bit qword into VU Data Memory (`qword_addr` in 16-byte units).
    #[inline]
    pub fn write_data_qword(&mut self, qword_addr: u16, qw: u128) {
        let mask = self.data_mem.len() - 1;
        let off = ((qword_addr as usize) * 16) & mask;
        self.data_mem[off..off + 16].copy_from_slice(&qw.to_le_bytes());
    }

    /// Reads a 4-lane `[f32; 4]` vector from VU Data Memory.
    #[inline]
    pub fn read_data_vec4(&self, qword_addr: u16) -> [f32; 4] {
        let bytes = self.read_data_qword(qword_addr).to_le_bytes();
        [
            f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]),
            f32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]),
            f32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]),
            f32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]),
        ]
    }

    /// Writes a 4-lane `[f32; 4]` vector into VU Data Memory.
    #[inline]
    pub fn write_data_vec4(&mut self, qword_addr: u16, v: [f32; 4]) {
        let mut bytes = [0u8; 16];
        bytes[0..4].copy_from_slice(&v[0].to_le_bytes());
        bytes[4..8].copy_from_slice(&v[1].to_le_bytes());
        bytes[8..12].copy_from_slice(&v[2].to_le_bytes());
        bytes[12..16].copy_from_slice(&v[3].to_le_bytes());
        self.write_data_qword(qword_addr, u128::from_le_bytes(bytes));
    }

    #[inline]
    pub fn vf_as_u128(&self, idx: usize) -> u128 {
        let v = self.vf[idx & 31];
        let mut bytes = [0u8; 16];
        bytes[0..4].copy_from_slice(&v[0].to_le_bytes());
        bytes[4..8].copy_from_slice(&v[1].to_le_bytes());
        bytes[8..12].copy_from_slice(&v[2].to_le_bytes());
        bytes[12..16].copy_from_slice(&v[3].to_le_bytes());
        u128::from_le_bytes(bytes)
    }

    #[inline]
    pub fn set_vf_u128(&mut self, idx: usize, val: u128) {
        let idx = idx & 31;
        if idx == 0 {
            return;
        }
        let b = val.to_le_bytes();
        self.vf[idx] = [
            f32::from_le_bytes([b[0], b[1], b[2], b[3]]),
            f32::from_le_bytes([b[4], b[5], b[6], b[7]]),
            f32::from_le_bytes([b[8], b[9], b[10], b[11]]),
            f32::from_le_bytes([b[12], b[13], b[14], b[15]]),
        ];
    }

    /// Starts executing a VU microprogram at `start_pc` (8-byte VLIW index) until its `E`-bit
    /// finishes (with a safety cap), pumping any `XGKICK` straight into `gs` (Path 1).
    pub fn run_microprogram(
        &mut self,
        start_pc: u16,
        mut gs: Option<&mut GsState>,
        max_steps: u32,
    ) {
        let t_run = self.prof_enabled.then(std::time::Instant::now);
        if let Some(mut jit) = self.jit_executor.take() {
            let handled = jit.run(self, start_pc, gs.as_deref_mut(), max_steps);
            self.jit_executor = Some(jit);
            if handled {
                if let Some(t) = t_run {
                    self.prof_exec_ns = self
                        .prof_exec_ns
                        .wrapping_add(t.elapsed().as_nanos() as u64);
                }
                return;
            }
        }
        self.pc = start_pc;
        self.running = true;
        let mut stop_after_next = false;
        let mut pending_branch: Option<u16> = None;

        for _ in 0..max_steps {
            if !self.running {
                break;
            }
            if self.q_delay > 0 {
                self.q_delay -= 1;
                if self.q_delay == 0 {
                    self.q = self.q_pending;
                }
            }
            if self.p_delay > 0 {
                self.p_delay -= 1;
                if self.p_delay == 0 {
                    self.p = self.p_pending;
                }
            }
            if self.clip_pipe != 0 {
                let stage0 = self.clip_pipe & 0xFF;
                self.clip_pipe >>= 8;
                if (stage0 & 0x80) != 0 {
                    self.clip_flags = ((self.clip_flags << 6) | (stage0 & 0x3F)) & 0x00FF_FFFF;
                }
            }
            let mask = (self.code_mem.len() / 8) - 1;
            let off = ((self.pc as usize) & mask) * 8;
            let lower = u32::from_le_bytes([
                self.code_mem[off],
                self.code_mem[off + 1],
                self.code_mem[off + 2],
                self.code_mem[off + 3],
            ]);
            let upper = u32::from_le_bytes([
                self.code_mem[off + 4],
                self.code_mem[off + 5],
                self.code_mem[off + 6],
                self.code_mem[off + 7],
            ]);

            let next_seq = self.pc.wrapping_add(1);
            let next_pc = pending_branch.take().unwrap_or(next_seq);
            let i_bit = (upper & (1 << 31)) != 0;
            let e_bit = (upper & (1 << 30)) != 0;

            // Real PS2 VU hardware: `WAITQ` / `WAITP` in the Lower slot stalls the pipeline
            // BEFORE the paired Upper instruction executes, so `MULq`/`ADDq`/etc. paired with
            // `WAITQ` in the same VLIW cycle reads the newly-completed `Q` (not the stale one!).
            if !i_bit && ((lower >> 25) & 0x7F) == 0x40 {
                let lo_op6 = lower & 0x3F;
                if (0x3C..=0x3F).contains(&lo_op6) {
                    let lo_sub = (((lower >> 6) & 0x1F) << 2) | (lo_op6 & 3);
                    if lo_sub == 0x3B && self.q_delay > 0 {
                        self.q = self.q_pending;
                        self.q_delay = 0;
                    } else if lo_sub == 0x7B && self.p_delay > 0 {
                        self.p = self.p_pending;
                        self.p_delay = 0;
                    }
                }
            }

            // Zero-copy parallel VLIW: only snapshot the single VF register written by Upper
            // (if Lower might read it) instead of copying the entire 512-byte VF register file.
            let upper_op6 = upper & 0x3F;
            let upper_dst_vf = if upper_op6 < 0x3C {
                ((upper >> 6) & 0x1F) as usize
            } else {
                let sub = (((upper >> 6) & 0x1F) << 2) | (upper_op6 & 3);
                if matches!(sub, 0x10..=0x17 | 0x1D) {
                    ((upper >> 16) & 0x1F) as usize
                } else {
                    0
                }
            };
            let pre_dst_val = self.vf[upper_dst_vf];
            self.exec_upper(upper);

            let mut new_branch = None;
            if i_bit {
                self.i_reg = f32::from_bits(lower);
            } else if upper_dst_vf != 0 {
                let post_upper_val = self.vf[upper_dst_vf];
                self.vf[upper_dst_vf] = pre_dst_val;
                new_branch = self.exec_lower(lower, next_seq, gs.as_deref_mut());
                // Merge Upper's lanes where Lower did not overwrite the same register.
                let after_lower = self.vf[upper_dst_vf];
                for lane in 0..4 {
                    if after_lower[lane].to_bits() == pre_dst_val[lane].to_bits() {
                        self.vf[upper_dst_vf][lane] = post_upper_val[lane];
                    }
                }
            } else {
                new_branch = self.exec_lower(lower, next_seq, gs.as_deref_mut());
            }

            self.vf[0] = [0.0, 0.0, 0.0, 1.0];
            self.vi[0] = 0;
            self.insns_executed += 1;
            self.pc = next_pc;
            pending_branch = new_branch;

            if stop_after_next {
                self.running = false;
                break;
            }
            if e_bit {
                stop_after_next = true;
            }
        }
        if self.q_delay > 0 {
            self.q = self.q_pending;
            self.q_delay = 0;
        }
        if self.p_delay > 0 {
            self.p = self.p_pending;
            self.p_delay = 0;
        }
        while self.clip_pipe != 0 {
            let stage0 = self.clip_pipe & 0xFF;
            self.clip_pipe >>= 8;
            if (stage0 & 0x80) != 0 {
                self.clip_flags = ((self.clip_flags << 6) | (stage0 & 0x3F)) & 0x00FF_FFFF;
            }
        }
        self.running = false;
        if let Some(t) = t_run {
            self.prof_exec_ns = self
                .prof_exec_ns
                .wrapping_add(t.elapsed().as_nanos() as u64);
        }
    }

    /// Executes an EE COP2 (VU0 Macro Mode, `rs = 0x10..=0x1F`) instruction, covering both
    /// Upper FP vector ops and Lower Special2 ops (`VMOVE`, `VMR32`, `VDIV`, `VSQRT`, `VRSQRT`,
    /// `VLQI`/`VSQI`, `VMTIR`/`VMFIR`, `VRNEXT`, `VIADD`/`VISUB`, `VCALLMS`).
    pub fn exec_macro(&mut self, word: u32) {
        let op6 = word & 0x3F;
        match op6 {
            0x30..=0x35 => {
                // VIADD / VISUB / VIADDI / VIAND / VIOR (identical bit layout to Lower Special `top == 0x40`)
                let lower = (0x40 << 25) | (word & 0x01FF_FFFF);
                let _ = self.exec_lower(lower, 0, None);
            }
            0x38 => {
                // VCALLMS imm15 (bits 6..21)
                let start_pc = ((word >> 6) & 0x7FFF) as u16;
                self.run_microprogram(start_pc, None, 4096);
            }
            0x39 => {
                // VCALLMSR (from CMSAR0 — uses current pc if set)
                let pc = self.pc;
                self.run_microprogram(pc, None, 4096);
            }
            0x3C..=0x3F => {
                let sub = ((word >> 6) & 0x1F) << 2 | (op6 & 3);
                if sub >= 0x30 {
                    // VMOVE/VMR32/VLQI/VSQI/VDIV/VSQRT/VRSQRT/VMTIR/VMFIR/VRNEXT/etc.
                    let lower = (0x40 << 25) | (word & 0x01FF_FFFF);
                    let _ = self.exec_lower(lower, 0, None);
                } else {
                    self.exec_upper(word);
                }
            }
            _ => self.exec_upper(word),
        }
        self.vf[0] = [0.0, 0.0, 0.0, 1.0];
        self.vi[0] = 0;
    }

    /// Executes a 32-bit VU upper floating-point vector instruction (also used by EE COP2 macro mode!).
    pub fn exec_upper(&mut self, upper: u32) {
        let dest = ((upper >> 21) & 0xF) as u8;
        let ft = ((upper >> 16) & 0x1F) as usize;
        let fs = ((upper >> 11) & 0x1F) as usize;
        let fd = ((upper >> 6) & 0x1F) as usize;
        let op6 = upper & 0x3F;

        let s = self.vf[fs];
        let t = self.vf[ft];
        let mut mac_val: Option<[f32; 4]> = None;

        match op6 {
            // ADDbc (x/y/z/w)
            0x00..=0x03 => {
                let bc = t[(op6 & 3) as usize];
                let res = [s[0] + bc, s[1] + bc, s[2] + bc, s[3] + bc];
                self.write_vf_masked(fd, dest, res);
                mac_val = Some(res);
            }
            // SUBbc
            0x04..=0x07 => {
                let bc = t[(op6 & 3) as usize];
                let res = [s[0] - bc, s[1] - bc, s[2] - bc, s[3] - bc];
                self.write_vf_masked(fd, dest, res);
                mac_val = Some(res);
            }
            // MADDbc
            0x08..=0x0B => {
                let bc = t[(op6 & 3) as usize];
                let a = self.acc;
                let res = [
                    a[0] + s[0] * bc,
                    a[1] + s[1] * bc,
                    a[2] + s[2] * bc,
                    a[3] + s[3] * bc,
                ];
                self.write_vf_masked(fd, dest, res);
                mac_val = Some(res);
            }
            // MSUBbc
            0x0C..=0x0F => {
                let bc = t[(op6 & 3) as usize];
                let a = self.acc;
                let res = [
                    a[0] - s[0] * bc,
                    a[1] - s[1] * bc,
                    a[2] - s[2] * bc,
                    a[3] - s[3] * bc,
                ];
                self.write_vf_masked(fd, dest, res);
                mac_val = Some(res);
            }
            // MAXbc (0x10..=0x13) / MINIbc (0x14..=0x17)
            0x10..=0x13 => {
                let bc = t[(op6 & 3) as usize];
                self.write_vf_masked(
                    fd,
                    dest,
                    [s[0].max(bc), s[1].max(bc), s[2].max(bc), s[3].max(bc)],
                );
            }
            0x14..=0x17 => {
                let bc = t[(op6 & 3) as usize];
                self.write_vf_masked(
                    fd,
                    dest,
                    [s[0].min(bc), s[1].min(bc), s[2].min(bc), s[3].min(bc)],
                );
            }
            // MULbc
            0x18..=0x1B => {
                let bc = t[(op6 & 3) as usize];
                let res = [s[0] * bc, s[1] * bc, s[2] * bc, s[3] * bc];
                self.write_vf_masked(fd, dest, res);
                mac_val = Some(res);
            }
            // MULq / MAXi / MULi / MINIi
            0x1C => {
                let q = self.q;
                let res = [s[0] * q, s[1] * q, s[2] * q, s[3] * q];
                self.write_vf_masked(fd, dest, res);
                mac_val = Some(res);
            }
            0x1D => {
                let i = self.i_reg;
                self.write_vf_masked(
                    fd,
                    dest,
                    [s[0].max(i), s[1].max(i), s[2].max(i), s[3].max(i)],
                );
            }
            0x1E => {
                let i = self.i_reg;
                let res = [s[0] * i, s[1] * i, s[2] * i, s[3] * i];
                self.write_vf_masked(fd, dest, res);
                mac_val = Some(res);
            }
            0x1F => {
                let i = self.i_reg;
                self.write_vf_masked(
                    fd,
                    dest,
                    [s[0].min(i), s[1].min(i), s[2].min(i), s[3].min(i)],
                );
            }
            // ADDq / MADDq / ADDi / MADDi / SUBq / MSUBq / SUBi / MSUBi
            0x20 => {
                let q = self.q;
                let res = [s[0] + q, s[1] + q, s[2] + q, s[3] + q];
                self.write_vf_masked(fd, dest, res);
                mac_val = Some(res);
            }
            0x21 => {
                let q = self.q;
                let a = self.acc;
                let res = [
                    a[0] + s[0] * q,
                    a[1] + s[1] * q,
                    a[2] + s[2] * q,
                    a[3] + s[3] * q,
                ];
                self.write_vf_masked(fd, dest, res);
                mac_val = Some(res);
            }
            0x22 => {
                let i = self.i_reg;
                let res = [s[0] + i, s[1] + i, s[2] + i, s[3] + i];
                self.write_vf_masked(fd, dest, res);
                mac_val = Some(res);
            }
            0x23 => {
                let i = self.i_reg;
                let a = self.acc;
                let res = [
                    a[0] + s[0] * i,
                    a[1] + s[1] * i,
                    a[2] + s[2] * i,
                    a[3] + s[3] * i,
                ];
                self.write_vf_masked(fd, dest, res);
                mac_val = Some(res);
            }
            0x24 => {
                let q = self.q;
                let res = [s[0] - q, s[1] - q, s[2] - q, s[3] - q];
                self.write_vf_masked(fd, dest, res);
                mac_val = Some(res);
            }
            0x25 => {
                let q = self.q;
                let a = self.acc;
                let res = [
                    a[0] - s[0] * q,
                    a[1] - s[1] * q,
                    a[2] - s[2] * q,
                    a[3] - s[3] * q,
                ];
                self.write_vf_masked(fd, dest, res);
                mac_val = Some(res);
            }
            0x26 => {
                let i = self.i_reg;
                let res = [s[0] - i, s[1] - i, s[2] - i, s[3] - i];
                self.write_vf_masked(fd, dest, res);
                mac_val = Some(res);
            }
            0x27 => {
                let i = self.i_reg;
                let a = self.acc;
                let res = [
                    a[0] - s[0] * i,
                    a[1] - s[1] * i,
                    a[2] - s[2] * i,
                    a[3] - s[3] * i,
                ];
                self.write_vf_masked(fd, dest, res);
                mac_val = Some(res);
            }
            0x28 => {
                let res = [s[0] + t[0], s[1] + t[1], s[2] + t[2], s[3] + t[3]];
                self.write_vf_masked(fd, dest, res);
                mac_val = Some(res);
            } // ADD
            0x29 => {
                let a = self.acc;
                let res = [
                    a[0] + s[0] * t[0],
                    a[1] + s[1] * t[1],
                    a[2] + s[2] * t[2],
                    a[3] + s[3] * t[3],
                ];
                self.write_vf_masked(fd, dest, res);
                mac_val = Some(res);
            }
            0x2A => {
                let res = [s[0] * t[0], s[1] * t[1], s[2] * t[2], s[3] * t[3]];
                self.write_vf_masked(fd, dest, res);
                mac_val = Some(res);
            } // MUL
            0x2B => self.write_vf_masked(
                fd,
                dest,
                [
                    s[0].max(t[0]),
                    s[1].max(t[1]),
                    s[2].max(t[2]),
                    s[3].max(t[3]),
                ],
            ),
            0x2C => {
                let res = [s[0] - t[0], s[1] - t[1], s[2] - t[2], s[3] - t[3]];
                self.write_vf_masked(fd, dest, res);
                mac_val = Some(res);
            } // SUB
            0x2D => {
                let a = self.acc;
                let res = [
                    a[0] - s[0] * t[0],
                    a[1] - s[1] * t[1],
                    a[2] - s[2] * t[2],
                    a[3] - s[3] * t[3],
                ];
                self.write_vf_masked(fd, dest, res);
                mac_val = Some(res);
            }
            0x2E => {
                // OPMSUB (cross-product step 2)
                let a = self.acc;
                let res = [
                    a[0] - s[1] * t[2],
                    a[1] - s[2] * t[0],
                    a[2] - s[0] * t[1],
                    a[3],
                ];
                self.write_vf_masked(fd, dest, res);
                mac_val = Some(res);
            }
            0x2F => self.write_vf_masked(
                fd,
                dest,
                [
                    s[0].min(t[0]),
                    s[1].min(t[1]),
                    s[2].min(t[2]),
                    s[3].min(t[3]),
                ],
            ),
            // Special2 (op6 = 0x3C..0x3F): ACC ops, FTOI/ITOF, ABS, CLIP, NOP
            0x3C..=0x3F => {
                let sub = ((upper >> 6) & 0x1F) << 2 | (op6 & 3);
                match sub {
                    // ADDAbc (0x00..=0x03) / SUBAbc (0x04..=0x07)
                    0x00..=0x03 => {
                        let bc = t[(sub & 3) as usize];
                        let res = [s[0] + bc, s[1] + bc, s[2] + bc, s[3] + bc];
                        self.write_acc_masked(dest, res);
                        mac_val = Some(res);
                    }
                    0x04..=0x07 => {
                        let bc = t[(sub & 3) as usize];
                        let res = [s[0] - bc, s[1] - bc, s[2] - bc, s[3] - bc];
                        self.write_acc_masked(dest, res);
                        mac_val = Some(res);
                    }
                    // MADDAbc (0x08..=0x0B) / MSUBAbc (0x0C..=0x0F)
                    0x08..=0x0B => {
                        let bc = t[(sub & 3) as usize];
                        let a = self.acc;
                        let res = [
                            a[0] + s[0] * bc,
                            a[1] + s[1] * bc,
                            a[2] + s[2] * bc,
                            a[3] + s[3] * bc,
                        ];
                        self.write_acc_masked(dest, res);
                        mac_val = Some(res);
                    }
                    0x0C..=0x0F => {
                        let bc = t[(sub & 3) as usize];
                        let a = self.acc;
                        let res = [
                            a[0] - s[0] * bc,
                            a[1] - s[1] * bc,
                            a[2] - s[2] * bc,
                            a[3] - s[3] * bc,
                        ];
                        self.write_acc_masked(dest, res);
                        mac_val = Some(res);
                    }
                    // ITOF0 / ITOF4 / ITOF12 / ITOF15
                    0x10..=0x13 => {
                        let div = match sub {
                            0x10 => 1.0f32,
                            0x11 => 16.0f32,
                            0x12 => 4096.0f32,
                            _ => 32768.0f32,
                        };
                        self.write_vf_masked(
                            ft,
                            dest,
                            [
                                ((s[0].to_bits() as i32) as f32) / div,
                                ((s[1].to_bits() as i32) as f32) / div,
                                ((s[2].to_bits() as i32) as f32) / div,
                                ((s[3].to_bits() as i32) as f32) / div,
                            ],
                        );
                    }
                    // FTOI0 / FTOI4 / FTOI12 / FTOI15
                    0x14..=0x17 => {
                        let mul = match sub {
                            0x14 => 1.0f32,
                            0x15 => 16.0f32,
                            0x16 => 4096.0f32,
                            _ => 32768.0f32,
                        };
                        self.write_vf_masked(
                            ft,
                            dest,
                            [
                                f32::from_bits(((s[0] * mul) as i32) as u32),
                                f32::from_bits(((s[1] * mul) as i32) as u32),
                                f32::from_bits(((s[2] * mul) as i32) as u32),
                                f32::from_bits(((s[3] * mul) as i32) as u32),
                            ],
                        );
                    }
                    // MULAbc (0x18..=0x1B) / MULAq (0x1C) / MULAi (0x1E)
                    0x18..=0x1B => {
                        let bc = t[(sub & 3) as usize];
                        let res = [s[0] * bc, s[1] * bc, s[2] * bc, s[3] * bc];
                        self.write_acc_masked(dest, res);
                        mac_val = Some(res);
                    }
                    0x1C => {
                        let q = self.q;
                        let res = [s[0] * q, s[1] * q, s[2] * q, s[3] * q];
                        self.write_acc_masked(dest, res);
                        mac_val = Some(res);
                    }
                    // ABS (0x1D)
                    0x1D => self.write_vf_masked(
                        ft,
                        dest,
                        [s[0].abs(), s[1].abs(), s[2].abs(), s[3].abs()],
                    ),
                    0x1E => {
                        let i = self.i_reg;
                        let res = [s[0] * i, s[1] * i, s[2] * i, s[3] * i];
                        self.write_acc_masked(dest, res);
                        mac_val = Some(res);
                    }
                    // CLIPw.xyz (4-cycle pipeline latency in VU micro mode!)
                    0x1F => {
                        let w = t[3].abs();
                        let mut bits = 0u32;
                        if s[0] > w {
                            bits |= 1 << 0;
                        }
                        if s[0] < -w {
                            bits |= 1 << 1;
                        }
                        if s[1] > w {
                            bits |= 1 << 2;
                        }
                        if s[1] < -w {
                            bits |= 1 << 3;
                        }
                        if s[2] > w {
                            bits |= 1 << 4;
                        }
                        if s[2] < -w {
                            bits |= 1 << 5;
                        }
                        if self.running {
                            self.clip_pipe = (self.clip_pipe & 0x00FF_FFFF) | ((0x80 | bits) << 24);
                        } else {
                            self.clip_flags = ((self.clip_flags << 6) | bits) & 0x00FF_FFFF;
                        }
                    }
                    // ADDAq / MADDAq / ADDAi / MADDAi / SUBAq / MSUBAq / SUBAi / MSUBAi
                    0x20 => {
                        let q = self.q;
                        let res = [s[0] + q, s[1] + q, s[2] + q, s[3] + q];
                        self.write_acc_masked(dest, res);
                        mac_val = Some(res);
                    }
                    0x21 => {
                        let q = self.q;
                        let a = self.acc;
                        let res = [
                            a[0] + s[0] * q,
                            a[1] + s[1] * q,
                            a[2] + s[2] * q,
                            a[3] + s[3] * q,
                        ];
                        self.write_acc_masked(dest, res);
                        mac_val = Some(res);
                    }
                    0x22 => {
                        let i = self.i_reg;
                        let res = [s[0] + i, s[1] + i, s[2] + i, s[3] + i];
                        self.write_acc_masked(dest, res);
                        mac_val = Some(res);
                    }
                    0x23 => {
                        let i = self.i_reg;
                        let a = self.acc;
                        let res = [
                            a[0] + s[0] * i,
                            a[1] + s[1] * i,
                            a[2] + s[2] * i,
                            a[3] + s[3] * i,
                        ];
                        self.write_acc_masked(dest, res);
                        mac_val = Some(res);
                    }
                    0x24 => {
                        let q = self.q;
                        let res = [s[0] - q, s[1] - q, s[2] - q, s[3] - q];
                        self.write_acc_masked(dest, res);
                        mac_val = Some(res);
                    }
                    0x25 => {
                        let q = self.q;
                        let a = self.acc;
                        let res = [
                            a[0] - s[0] * q,
                            a[1] - s[1] * q,
                            a[2] - s[2] * q,
                            a[3] - s[3] * q,
                        ];
                        self.write_acc_masked(dest, res);
                        mac_val = Some(res);
                    }
                    0x26 => {
                        let i = self.i_reg;
                        let res = [s[0] - i, s[1] - i, s[2] - i, s[3] - i];
                        self.write_acc_masked(dest, res);
                        mac_val = Some(res);
                    }
                    0x27 => {
                        let i = self.i_reg;
                        let a = self.acc;
                        let res = [
                            a[0] - s[0] * i,
                            a[1] - s[1] * i,
                            a[2] - s[2] * i,
                            a[3] - s[3] * i,
                        ];
                        self.write_acc_masked(dest, res);
                        mac_val = Some(res);
                    }
                    // ADDA / MADDA / MULA / SUBA / MSUBA / OPMULA
                    0x28 => {
                        let res = [s[0] + t[0], s[1] + t[1], s[2] + t[2], s[3] + t[3]];
                        self.write_acc_masked(dest, res);
                        mac_val = Some(res);
                    }
                    0x29 => {
                        let a = self.acc;
                        let res = [
                            a[0] + s[0] * t[0],
                            a[1] + s[1] * t[1],
                            a[2] + s[2] * t[2],
                            a[3] + s[3] * t[3],
                        ];
                        self.write_acc_masked(dest, res);
                        mac_val = Some(res);
                    }
                    0x2A => {
                        let res = [s[0] * t[0], s[1] * t[1], s[2] * t[2], s[3] * t[3]];
                        self.write_acc_masked(dest, res);
                        mac_val = Some(res);
                    }
                    0x2C => {
                        let res = [s[0] - t[0], s[1] - t[1], s[2] - t[2], s[3] - t[3]];
                        self.write_acc_masked(dest, res);
                        mac_val = Some(res);
                    }
                    0x2D => {
                        let a = self.acc;
                        let res = [
                            a[0] - s[0] * t[0],
                            a[1] - s[1] * t[1],
                            a[2] - s[2] * t[2],
                            a[3] - s[3] * t[3],
                        ];
                        self.write_acc_masked(dest, res);
                        mac_val = Some(res);
                    }
                    0x2E => {
                        let res = [s[1] * t[2], s[2] * t[0], s[0] * t[1], self.acc[3]];
                        self.write_acc_masked(dest, res);
                        mac_val = Some(res);
                    }
                    // NOP (0x2F) and others
                    _ => {}
                }
            }
            _ => {}
        }

        if let Some(res) = mac_val {
            self.update_mac_flags(dest, res);
        }
    }

    fn exec_lower(&mut self, lower: u32, next_seq: u16, gs: Option<&mut GsState>) -> Option<u16> {
        let top = (lower >> 25) & 0x7F;
        let dest = ((lower >> 21) & 0xF) as u8;
        let it = ((lower >> 16) & 0x1F) as usize;
        let is = ((lower >> 11) & 0x1F) as usize;
        let id = ((lower >> 6) & 0x1F) as usize;
        let imm11 = ((lower & 0x7FF) as i16) << 5 >> 5;

        match top {
            0x00 => {
                // LQ ft, imm11(is)
                let addr = self.vi[is & 15].wrapping_add(imm11 as u16);
                let v = self.read_data_vec4(addr);
                self.write_vf_masked(it, dest, v);
            }
            0x01 => {
                // SQ fs, imm11(it)
                let addr = self.vi[it & 15].wrapping_add(imm11 as u16);
                let mut cur = self.read_data_vec4(addr);
                let src = self.vf[is];
                apply_mask(&mut cur, src, dest);
                self.write_data_vec4(addr, cur);
            }
            0x04 => {
                // ILW it, imm11(is)
                let addr = self.vi[is & 15].wrapping_add(imm11 as u16);
                let v = self.read_data_vec4(addr);
                let lane = match dest {
                    8 => 0,
                    4 => 1,
                    2 => 2,
                    _ => 3,
                };
                self.set_vi(it & 15, v[lane].to_bits() as u16);
            }
            0x05 => {
                // ISW it, imm11(is): store low 16 bits of vi[it] into (vi[is] + imm11)
                let addr = self.vi[is & 15].wrapping_add(imm11 as u16);
                let mut cur = self.read_data_vec4(addr);
                let val = f32::from_bits(self.vi[it & 15] as u32);
                apply_mask(&mut cur, [val; 4], dest);
                self.write_data_vec4(addr, cur);
            }
            0x08 => {
                // IADDIU it, is, imm15
                let imm15 = ((lower & 0x7FF) | (((lower >> 21) & 0xF) << 11)) as u16;
                self.set_vi(it & 15, self.vi[is & 15].wrapping_add(imm15));
            }
            0x09 => {
                let imm15 = ((lower & 0x7FF) | (((lower >> 21) & 0xF) << 11)) as u16;
                self.set_vi(it & 15, self.vi[is & 15].wrapping_sub(imm15));
            }
            0x10 => {
                // FCEQ vi01, imm24
                let imm24 = lower & 0x00FF_FFFF;
                self.set_vi(1, u16::from((self.clip_flags & 0x00FF_FFFF) == imm24));
            }
            0x11 => {
                // FCSET imm24
                self.clip_flags = lower & 0x00FF_FFFF;
            }
            0x12 => {
                // FCAND vi01, imm24
                let imm24 = lower & 0x00FF_FFFF;
                self.set_vi(1, u16::from((self.clip_flags & imm24) != 0));
            }
            0x13 => {
                // FCOR vi01, imm24
                let imm24 = lower & 0x00FF_FFFF;
                self.set_vi(
                    1,
                    u16::from(((self.clip_flags | imm24) & 0x00FF_FFFF) == 0x00FF_FFFF),
                );
            }
            0x14 => {
                // FSEQ it, imm12
                let imm12 = (lower & 0xFFF) as u16;
                self.set_vi(it & 15, u16::from((self.status_flags & 0xFFF) == imm12));
            }
            0x15 => {
                // FSSET imm12
                self.status_flags = (lower & 0xFFF) as u16;
            }
            0x16 => {
                // FSAND it, imm12
                let imm12 = (lower & 0xFFF) as u16;
                self.set_vi(it & 15, self.status_flags & imm12);
            }
            0x17 => {
                // FSOR it, imm12
                let imm12 = (lower & 0xFFF) as u16;
                self.set_vi(it & 15, self.status_flags | imm12);
            }
            0x18 => {
                // FMEQ it, is
                self.set_vi(it & 15, u16::from(self.mac_flags == self.vi[is & 15]));
            }
            0x1A => {
                // FMAND it, is
                self.set_vi(it & 15, self.mac_flags & self.vi[is & 15]);
            }
            0x1B => {
                // FMOR it, is
                self.set_vi(it & 15, self.mac_flags | self.vi[is & 15]);
            }
            0x1C => {
                // FCGET it
                self.set_vi(it & 15, (self.clip_flags & 0xFFF) as u16);
            }
            0x20 => return Some(next_seq.wrapping_add(imm11 as u16)), // B
            0x21 => {
                self.set_vi(it & 15, next_seq.wrapping_add(1));
                return Some(next_seq.wrapping_add(imm11 as u16)); // BAL
            }
            0x24 => return Some(self.vi[is & 15]), // JR
            0x25 => {
                let tgt = self.vi[is & 15];
                self.set_vi(it & 15, next_seq.wrapping_add(1));
                return Some(tgt); // JALR
            }
            0x28 => {
                if self.vi[is & 15] == self.vi[it & 15] {
                    return Some(next_seq.wrapping_add(imm11 as u16)); // IBEQ
                }
            }
            0x29 => {
                if self.vi[is & 15] != self.vi[it & 15] {
                    return Some(next_seq.wrapping_add(imm11 as u16)); // IBNE
                }
            }
            0x2C => {
                if (self.vi[is & 15] as i16) < 0 {
                    return Some(next_seq.wrapping_add(imm11 as u16)); // IBLTZ
                }
            }
            0x2D => {
                if (self.vi[is & 15] as i16) > 0 {
                    return Some(next_seq.wrapping_add(imm11 as u16)); // IBGTZ
                }
            }
            0x2E => {
                if (self.vi[is & 15] as i16) <= 0 {
                    return Some(next_seq.wrapping_add(imm11 as u16)); // IBLEZ
                }
            }
            0x2F => {
                if (self.vi[is & 15] as i16) >= 0 {
                    return Some(next_seq.wrapping_add(imm11 as u16)); // IBGEZ
                }
            }
            // Lower Special (`top == 0x40`)
            0x40 => {
                let op6 = lower & 0x3F;
                match op6 {
                    0x30 => self.set_vi(id & 15, self.vi[is & 15].wrapping_add(self.vi[it & 15])), // IADD
                    0x31 => self.set_vi(id & 15, self.vi[is & 15].wrapping_sub(self.vi[it & 15])), // ISUB
                    0x32 => {
                        let imm5 = (((lower >> 6) & 0x1F) as i8) << 3 >> 3;
                        self.set_vi(it & 15, self.vi[is & 15].wrapping_add(imm5 as i16 as u16));
                        // IADDI
                    }
                    0x34 => self.set_vi(id & 15, self.vi[is & 15] & self.vi[it & 15]), // IAND
                    0x35 => self.set_vi(id & 15, self.vi[is & 15] | self.vi[it & 15]), // IOR
                    0x3C..=0x3F => {
                        let sub = ((lower >> 6) & 0x1F) << 2 | (op6 & 3);
                        match sub {
                            0x30 => self.write_vf_masked(it, dest, self.vf[is]), // MOVE
                            0x31 => {
                                let s = self.vf[is];
                                self.write_vf_masked(it, dest, [s[1], s[2], s[3], s[0]]);
                                // MR32
                            }
                            0x34 => {
                                // LQI ft, (is++)
                                let addr = self.vi[is & 15];
                                let v = self.read_data_vec4(addr);
                                self.write_vf_masked(it, dest, v);
                                self.set_vi(is & 15, addr.wrapping_add(1));
                            }
                            0x35 => {
                                // SQI fs, (it++)
                                let addr = self.vi[it & 15];
                                let mut cur = self.read_data_vec4(addr);
                                apply_mask(&mut cur, self.vf[is], dest);
                                self.write_data_vec4(addr, cur);
                                self.set_vi(it & 15, addr.wrapping_add(1));
                            }
                            0x36 => {
                                // LQD ft, (--is)
                                let addr = self.vi[is & 15].wrapping_sub(1);
                                self.set_vi(is & 15, addr);
                                let v = self.read_data_vec4(addr);
                                self.write_vf_masked(it, dest, v);
                            }
                            0x37 => {
                                // SQD fs, (--it)
                                let addr = self.vi[it & 15].wrapping_sub(1);
                                self.set_vi(it & 15, addr);
                                let mut cur = self.read_data_vec4(addr);
                                apply_mask(&mut cur, self.vf[is], dest);
                                self.write_data_vec4(addr, cur);
                            }
                            0x38 => {
                                // DIV Q, fs[fsf], ft[ftf] (7-cycle FDIV pipeline in micro mode)
                                let fsf = ((lower >> 21) & 3) as usize;
                                let ftf = ((lower >> 23) & 3) as usize;
                                let den = self.vf[it][ftf];
                                let res = if den == 0.0 {
                                    if self.vf[is][fsf].is_sign_negative() {
                                        -f32::MAX
                                    } else {
                                        f32::MAX
                                    }
                                } else {
                                    self.vf[is][fsf] / den
                                };
                                if self.running {
                                    self.q_pending = res;
                                    self.q_delay = 7;
                                } else {
                                    self.q = res;
                                    self.q_delay = 0;
                                }
                            }
                            0x39 => {
                                // SQRT Q, ft[ftf] (7-cycle FDIV pipeline in micro mode)
                                let ftf = ((lower >> 23) & 3) as usize;
                                let res = self.vf[it][ftf].abs().sqrt();
                                if self.running {
                                    self.q_pending = res;
                                    self.q_delay = 7;
                                } else {
                                    self.q = res;
                                    self.q_delay = 0;
                                }
                            }
                            0x3A => {
                                // RSQRT Q, fs[fsf], ft[ftf] (13-cycle FDIV pipeline in micro mode)
                                let fsf = ((lower >> 21) & 3) as usize;
                                let ftf = ((lower >> 23) & 3) as usize;
                                let den = self.vf[it][ftf].abs().sqrt();
                                let res = if den == 0.0 {
                                    f32::MAX
                                } else {
                                    self.vf[is][fsf] / den
                                };
                                if self.running {
                                    self.q_pending = res;
                                    self.q_delay = 13;
                                } else {
                                    self.q = res;
                                    self.q_delay = 0;
                                }
                            }
                            0x3B => {
                                // WAITQ: stall until pending DIV/SQRT/RSQRT commits to Q
                                if self.q_delay > 0 {
                                    self.q = self.q_pending;
                                    self.q_delay = 0;
                                }
                            }
                            0x3C => {
                                // MTIR it, fs[fsf]
                                let fsf = ((lower >> 21) & 3) as usize;
                                self.set_vi(it & 15, self.vf[is][fsf].to_bits() as u16);
                            }
                            0x3D => {
                                // MFIR ft, is (sign-extended 16-bit integer into vf lanes)
                                let v = f32::from_bits((self.vi[is & 15] as i16) as i32 as u32);
                                self.write_vf_masked(it, dest, [v; 4]);
                            }
                            0x3E => {
                                // ILWR it, (is)
                                let addr = self.vi[is & 15];
                                let v = self.read_data_vec4(addr);
                                let lane = match dest {
                                    8 => 0,
                                    4 => 1,
                                    2 => 2,
                                    _ => 3,
                                };
                                self.set_vi(it & 15, v[lane].to_bits() as u16);
                            }
                            0x3F => {
                                // ISWR it, (is): store low 16 bits of vi[it] into (vi[is])
                                let addr = self.vi[is & 15];
                                let mut cur = self.read_data_vec4(addr);
                                let val = f32::from_bits(self.vi[it & 15] as u32);
                                apply_mask(&mut cur, [val; 4], dest);
                                self.write_data_vec4(addr, cur);
                            }
                            0x40 => {
                                // RNEXT ft
                                let x = (self.r_reg >> 4) & 1;
                                let y = (self.r_reg >> 22) & 1;
                                self.r_reg =
                                    0x3F80_0000 | (((self.r_reg << 1) | (x ^ y)) & 0x7F_FFFF);
                                let f = f32::from_bits(self.r_reg);
                                self.write_vf_masked(it, dest, [f; 4]);
                            }
                            0x41 => {
                                // RGET ft
                                let f = f32::from_bits(self.r_reg);
                                self.write_vf_masked(it, dest, [f; 4]);
                            }
                            0x42 => {
                                // RINIT fs[fsf]
                                let fsf = ((lower >> 21) & 3) as usize;
                                self.r_reg = 0x3F80_0000 | (self.vf[is][fsf].to_bits() & 0x7F_FFFF);
                            }
                            0x43 => {
                                // RXOR fs[fsf]
                                let fsf = ((lower >> 21) & 3) as usize;
                                self.r_reg = 0x3F80_0000
                                    | ((self.r_reg ^ self.vf[is][fsf].to_bits()) & 0x7F_FFFF);
                            }
                            0x64 => {
                                // MFP ft
                                self.write_vf_masked(it, dest, [self.p; 4]);
                            }
                            0x68 => {
                                // XTOP it: read VIF1 latched double-buffer TOP qword address
                                self.set_vi(it & 15, self.xtop);
                            }
                            0x69 => {
                                // XITOP it: read VIF1 latched ITOP vertex/item count
                                self.set_vi(it & 15, self.xitop);
                            }
                            0x6C => {
                                // XGKICK is: kick GIF Path 1 packet straight from VU1 Data RAM into GS!
                                if let Some(gs) = gs {
                                    self.execute_xgkick(self.vi[is & 15], gs);
                                }
                            }
                            // VU1 Elementary Function Unit (EFU -> P register, pipelined in micro mode)
                            0x70 => {
                                // ESADD (11 cycles)
                                let s = self.vf[is];
                                let res = s[0] * s[0] + s[1] * s[1] + s[2] * s[2];
                                self.schedule_p(res, 11);
                            }
                            0x71 => {
                                // ERSADD (18 cycles)
                                let s = self.vf[is];
                                let d = s[0] * s[0] + s[1] * s[1] + s[2] * s[2];
                                let res = if d == 0.0 { f32::MAX } else { 1.0 / d };
                                self.schedule_p(res, 18);
                            }
                            0x72 => {
                                // ELENG (18 cycles)
                                let s = self.vf[is];
                                let res = (s[0] * s[0] + s[1] * s[1] + s[2] * s[2]).sqrt();
                                self.schedule_p(res, 18);
                            }
                            0x73 => {
                                // ERLENG (24 cycles)
                                let s = self.vf[is];
                                let d = (s[0] * s[0] + s[1] * s[1] + s[2] * s[2]).sqrt();
                                let res = if d == 0.0 { f32::MAX } else { 1.0 / d };
                                self.schedule_p(res, 24);
                            }
                            0x74 => {
                                // EATANxy (54 cycles)
                                let s = self.vf[is];
                                self.schedule_p(s[1].atan2(s[0]), 54);
                            }
                            0x75 => {
                                // EATANxz (54 cycles)
                                let s = self.vf[is];
                                self.schedule_p(s[2].atan2(s[0]), 54);
                            }
                            0x76 => {
                                // ESUM (12 cycles)
                                let s = self.vf[is];
                                self.schedule_p(s[0] + s[1] + s[2] + s[3], 12);
                            }
                            0x78 => {
                                // ERCPR (12 cycles)
                                let fsf = ((lower >> 21) & 3) as usize;
                                let d = self.vf[is][fsf];
                                let res = if d == 0.0 { f32::MAX } else { 1.0 / d };
                                self.schedule_p(res, 12);
                            }
                            0x79 => {
                                // ESQRT (12 cycles)
                                let fsf = ((lower >> 21) & 3) as usize;
                                self.schedule_p(self.vf[is][fsf].abs().sqrt(), 12);
                            }
                            0x7A => {
                                // ERSQRT (18 cycles)
                                let fsf = ((lower >> 21) & 3) as usize;
                                let d = self.vf[is][fsf].abs().sqrt();
                                let res = if d == 0.0 { f32::MAX } else { 1.0 / d };
                                self.schedule_p(res, 18);
                            }
                            0x7B => {
                                // WAITP: stall until pending EFU operation commits to P
                                if self.p_delay > 0 {
                                    self.p = self.p_pending;
                                    self.p_delay = 0;
                                }
                            }
                            0x7C => {
                                // ESIN (29 cycles)
                                let fsf = ((lower >> 21) & 3) as usize;
                                self.schedule_p(self.vf[is][fsf].sin(), 29);
                            }
                            0x7D => {
                                // EATAN (54 cycles)
                                let fsf = ((lower >> 21) & 3) as usize;
                                self.schedule_p(self.vf[is][fsf].atan(), 54);
                            }
                            0x7E => {
                                // EEXP (44 cycles)
                                let fsf = ((lower >> 21) & 3) as usize;
                                self.schedule_p((-self.vf[is][fsf]).exp(), 44);
                            }
                            _ => {}
                        }
                    }
                    _ => {}
                }
            }
            _ => {}
        }
        None
    }

    #[inline]
    fn schedule_p(&mut self, value: f32, delay: u8) {
        if self.running {
            self.p_pending = value;
            self.p_delay = delay;
        } else {
            self.p = value;
            self.p_delay = 0;
        }
    }

    /// Public wrapper for native VU1 JIT slow-path fallback on rare Lower opcodes.
    pub fn exec_lower_pub(
        &mut self,
        lower: u32,
        next_seq: u16,
        gs: Option<&mut GsState>,
    ) -> Option<u16> {
        self.exec_lower(lower, next_seq, gs)
    }

    /// Public wrapper for native VU1 JIT `XGKICK` helper calls.
    pub fn execute_xgkick_pub(&mut self, start_qw: u16, gs: &mut GsState) {
        self.execute_xgkick(start_qw, gs);
    }

    /// Streams a GIF packet starting at VU1 Data Memory qword `start_qw` into `gs` (Path 1).
    fn execute_xgkick(&mut self, start_qw: u16, gs: &mut GsState) {
        let t0 = self.prof_enabled.then(std::time::Instant::now);
        self.xgkick_count += 1;
        gs.with_gif_path1(|gs| self.transfer_xgkick(start_qw, gs));
        if let Some(t) = t0 {
            self.prof_xgkick_ns = self
                .prof_xgkick_ns
                .wrapping_add(t.elapsed().as_nanos() as u64);
        }
    }

    fn transfer_xgkick(&self, start_qw: u16, gs: &mut GsState) {
        let mut cursor = start_qw;
        let dmem_qwords = self.data_mem.len() / 16;
        let max_qwords = dmem_qwords.min(1024);
        let mut emitted = 0usize;

        while emitted < max_qwords {
            let raw_tag = self.read_data_qword(cursor);
            let tag = GifTag::decode(raw_tag);
            let data_qwords = match tag.format {
                GifFormat::Packed => (tag.nloop as usize) * (tag.nreg as usize),
                GifFormat::RegList => ((tag.nloop as usize) * (tag.nreg as usize)).div_ceil(2),
                GifFormat::Image | GifFormat::Disable => tag.nloop as usize,
            };
            let take_data = data_qwords.min(max_qwords.saturating_sub(emitted + 1));
            if take_data != 0 {
                let start = (usize::from(cursor) + 1) & (dmem_qwords - 1);
                let tail = take_data.min(dmem_qwords - start);
                let s1 = &self.data_mem[start * 16..(start + tail) * 16];
                let s2 = if tail < take_data {
                    &self.data_mem[..(take_data - tail) * 16]
                } else {
                    &[]
                };
                gs.push_gif_path1_packet(raw_tag, tag, s1, s2);
            } else {
                gs.push_gif_path1_packet(raw_tag, tag, &[], &[]);
            }
            let pkt_qwords = 1 + take_data;
            cursor = cursor.wrapping_add(pkt_qwords as u16);
            emitted += pkt_qwords;

            if tag.eop {
                break;
            }
        }
    }

    #[inline]
    fn set_vi(&mut self, idx: usize, val: u16) {
        if idx != 0 {
            self.vi[idx] = val;
        }
    }

    #[inline]
    fn write_vf_masked(&mut self, idx: usize, dest: u8, val: [f32; 4]) {
        if idx == 0 {
            return;
        }
        apply_mask(&mut self.vf[idx & 31], val, dest);
    }

    #[inline]
    fn write_acc_masked(&mut self, dest: u8, val: [f32; 4]) {
        apply_mask(&mut self.acc, val, dest);
        self.update_mac_flags(dest, val);
    }

    /// Updates VU MAC (`Z`/`S`/`U`/`O` per XYZW lane) and Status flags after FMAC arithmetic ops.
    #[inline]
    fn update_mac_flags(&mut self, dest: u8, val: [f32; 4]) {
        let mut mac = 0u16;
        for (lane, &v) in val.iter().enumerate() {
            let bit_pos = 3 - lane; // X=bit 3, Y=bit 2, Z=bit 1, W=bit 0
            if ((dest >> bit_pos) & 1) != 0 {
                let bits = v.to_bits();
                if (bits & 0x7FFF_FFFF) == 0 {
                    mac |= 1u16 << bit_pos; // Zero
                }
                if (bits & 0x8000_0000) != 0 {
                    mac |= 1u16 << (bit_pos + 4); // Sign
                }
            }
        }
        self.mac_flags = mac;
        let z = u16::from((mac & 0x000F) != 0);
        let s = u16::from((mac & 0x00F0) != 0);
        let sticky = (self.status_flags & 0x0FC0) | (z << 6) | (s << 7);
        self.status_flags = sticky | z | (s << 1);
    }
}

#[inline]
fn apply_mask(dst: &mut [f32; 4], src: [f32; 4], dest: u8) {
    if (dest & 0x8) != 0 {
        dst[0] = src[0];
    }
    if (dest & 0x4) != 0 {
        dst[1] = src[1];
    }
    if (dest & 0x2) != 0 {
        dst[2] = src[2];
    }
    if (dest & 0x1) != 0 {
        dst[3] = src[3];
    }
}
