//! High-Level Emulation (HLE) of the PlayStation 2 EE Kernel (`0x01..0x7F` syscalls):
//! Threads, Semaphores, INTC/DMAC interrupt handler tables, SIF DMA/registers, and memory sizing.
//!
//! Enables bare PS2 ELF binaries and homebrew to execute standard PS2SDK kernel calls without
//! requiring a proprietary BIOS image, while remaining completely transparent when a real BIOS
//! takes over exception vectors.

#![forbid(unsafe_code)]

use crate::dmac::Dmac;
use crate::hw::EeHw;
use crate::memory::{IOP_RAM_SIZE, MAIN_RAM_SIZE, MemoryMap, resolve_ee_addr};
use ps2_gs::GsState;

/// HLE EE Kernel thread control block (`ee_thread_t`).
#[derive(Debug, Clone)]
pub struct EeThread {
    pub id: i32,
    pub func: u32,
    pub stack: u32,
    pub stack_size: u32,
    pub gp_reg: u32,
    pub initial_priority: i32,
    pub current_priority: i32,
    /// `0x01` = THS_RUN, `0x02` = THS_READY, `0x04` = THS_WAIT, `0x10` = THS_DORMANT.
    pub status: u32,
    pub wakeup_count: i32,
    pub active: bool,
}

/// HLE EE Kernel semaphore (`ee_sema_t`).
#[derive(Debug, Clone)]
pub struct EeSema {
    pub id: i32,
    pub count: i32,
    pub max_count: i32,
    pub init_count: i32,
    pub attr: u32,
    pub option: u32,
    pub active: bool,
}

/// Registered INTC or DMAC interrupt callback entry.
#[derive(Debug, Clone, Copy)]
pub struct IrqHandlerEntry {
    pub id: i32,
    pub cause: u32,
    pub handler_pc: u32,
    pub arg: u32,
    pub active: bool,
}

/// HLE PlayStation 2 EE Kernel state owned by `EeCpu`.
#[derive(Debug, Clone)]
pub struct EeKernel {
    pub threads: Vec<EeThread>,
    pub current_thread_id: i32,
    pub semas: Vec<EeSema>,
    pub intc_handlers: Vec<IrqHandlerEntry>,
    pub dmac_handlers: Vec<IrqHandlerEntry>,
    pub sif_regs: [u32; 32],
    pub next_sif_dma_id: u32,
}

impl Default for EeKernel {
    fn default() -> Self {
        Self::new()
    }
}

impl EeKernel {
    pub fn new() -> Self {
        let main_thread = EeThread {
            id: 1,
            func: 0x0010_0000,
            stack: 0x01FF_0000,
            stack_size: 0x10000,
            gp_reg: 0,
            initial_priority: 64,
            current_priority: 64,
            status: 0x01, // THS_RUN
            wakeup_count: 0,
            active: true,
        };
        Self {
            threads: vec![main_thread],
            current_thread_id: 1,
            semas: Vec::new(),
            intc_handlers: Vec::new(),
            dmac_handlers: Vec::new(),
            sif_regs: [0; 32],
            next_sif_dma_id: 1,
        }
    }

    pub fn reset(&mut self) {
        *self = Self::new();
    }

    /// Dispatches one EE Kernel syscall (`code = |$v1| & 0xFF`, `args = [$a0..$a3]`)
    /// and returns `(ret_v0, should_halt)`.
    pub fn dispatch(
        &mut self,
        code: u8,
        args: [u32; 4],
        mem: &mut MemoryMap,
        dmac: &mut Dmac,
        hw: &mut EeHw,
        gs: &mut GsState,
    ) -> (u64, bool) {
        let mut halt = false;
        let ret = match code {
            0x02 => {
                // SetGsCrt(interlace, mode, field)
                gs.priv_regs.smode2 = ((args[0] & 1) as u64) | (((args[2] & 1) as u64) << 1);
                gs.crt_mode = (args[1] & 0xFF) as u8;
                0
            }
            0x04 => {
                // Exit
                halt = true;
                0
            }
            0x10 => {
                // AddIntcHandler(cause, handler, next, arg)
                let id = (self.intc_handlers.len() as i32) + 1;
                self.intc_handlers.push(IrqHandlerEntry {
                    id,
                    cause: args[0],
                    handler_pc: args[1],
                    arg: args[3],
                    active: true,
                });
                id as i64 as u64
            }
            0x11 => {
                // RemoveIntcHandler(cause, handler_id)
                let mut removed = 0u64;
                for h in &mut self.intc_handlers {
                    if h.active && h.cause == args[0] && h.id == args[1] as i32 {
                        h.active = false;
                        removed = 1;
                        break;
                    }
                }
                removed
            }
            0x12 => {
                // AddDmacHandler(channel, handler, next, arg)
                let id = (self.dmac_handlers.len() as i32) + 1;
                self.dmac_handlers.push(IrqHandlerEntry {
                    id,
                    cause: args[0],
                    handler_pc: args[1],
                    arg: args[3],
                    active: true,
                });
                id as i64 as u64
            }
            0x13 => {
                // RemoveDmacHandler(channel, handler_id)
                let mut removed = 0u64;
                for h in &mut self.dmac_handlers {
                    if h.active && h.cause == args[0] && h.id == args[1] as i32 {
                        h.active = false;
                        removed = 1;
                        break;
                    }
                }
                removed
            }
            0x14 => {
                // EnableIntc(cause)
                let bit = 1u32.wrapping_shl(args[0] & 31);
                let prev = (hw.intc.mask & bit) != 0;
                hw.intc.mask |= bit;
                u64::from(!prev)
            }
            0x15 => {
                // DisableIntc(cause)
                let bit = 1u32.wrapping_shl(args[0] & 31);
                let prev = (hw.intc.mask & bit) != 0;
                hw.intc.mask &= !bit;
                u64::from(prev)
            }
            0x16 => {
                // EnableDmac(channel)
                let bit = 1u32.wrapping_shl(16 + (args[0] & 15));
                let prev = (dmac.d_stat & bit) != 0;
                dmac.d_stat |= bit;
                u64::from(!prev)
            }
            0x17 => {
                // DisableDmac(channel)
                let bit = 1u32.wrapping_shl(16 + (args[0] & 15));
                let prev = (dmac.d_stat & bit) != 0;
                dmac.d_stat &= !bit;
                u64::from(prev)
            }
            0x20 => {
                // CreateThread(ee_thread_t *param)
                let p = args[0];
                let func = read_ram_u32(mem, p.wrapping_add(4));
                let stack = read_ram_u32(mem, p.wrapping_add(8));
                let stack_size = read_ram_u32(mem, p.wrapping_add(12));
                let gp_reg = read_ram_u32(mem, p.wrapping_add(16));
                let prio = read_ram_u32(mem, p.wrapping_add(20)) as i32;
                let id = (self.threads.len() as i32) + 1;
                self.threads.push(EeThread {
                    id,
                    func,
                    stack,
                    stack_size,
                    gp_reg,
                    initial_priority: prio,
                    current_priority: prio,
                    status: 0x10, // THS_DORMANT
                    wakeup_count: 0,
                    active: true,
                });
                id as i64 as u64
            }
            0x21 => {
                // DeleteThread(tid)
                if let Some(t) = self.find_thread_mut(args[0] as i32) {
                    t.active = false;
                    t.id as i64 as u64
                } else {
                    (-1i64) as u64
                }
            }
            0x22 => {
                // StartThread(tid, arg)
                if let Some(t) = self.find_thread_mut(args[0] as i32) {
                    t.status = 0x02; // THS_READY
                    t.id as i64 as u64
                } else {
                    (-1i64) as u64
                }
            }
            0x23 => {
                // ExitThread
                let tid = self.current_thread_id;
                if let Some(t) = self.find_thread_mut(tid) {
                    t.status = 0x10; // THS_DORMANT
                }
                0
            }
            0x29 => {
                // ChangeThreadPriority(tid, prio)
                if let Some(t) = self.find_thread_mut(args[0] as i32) {
                    let old = t.current_priority;
                    t.current_priority = args[1] as i32;
                    old as i64 as u64
                } else {
                    (-1i64) as u64
                }
            }
            0x2F => self.current_thread_id as i64 as u64, // GetThreadId
            0x30 => {
                // ReferThreadStatus(tid, ee_thread_status_t *info)
                let tid = args[0] as i32;
                let out_ptr = args[1];
                if let Some(t) = self.threads.iter().find(|t| t.active && t.id == tid) {
                    write_ram_u32(mem, out_ptr, t.status);
                    write_ram_u32(mem, out_ptr.wrapping_add(4), t.func);
                    write_ram_u32(mem, out_ptr.wrapping_add(8), t.stack);
                    write_ram_u32(mem, out_ptr.wrapping_add(12), t.stack_size);
                    write_ram_u32(mem, out_ptr.wrapping_add(16), t.gp_reg);
                    write_ram_u32(mem, out_ptr.wrapping_add(20), t.initial_priority as u32);
                    write_ram_u32(mem, out_ptr.wrapping_add(24), t.current_priority as u32);
                    t.status as u64
                } else {
                    (-1i64) as u64
                }
            }
            0x32 => {
                // SleepThread
                let tid = self.current_thread_id;
                if let Some(t) = self.find_thread_mut(tid) {
                    if t.wakeup_count > 0 {
                        t.wakeup_count -= 1;
                    } else {
                        t.status = 0x04; // THS_WAIT
                    }
                    0
                } else {
                    (-1i64) as u64
                }
            }
            0x33 | 0x34 => {
                // WakeupThread / iWakeupThread
                if let Some(t) = self.find_thread_mut(args[0] as i32) {
                    if t.status == 0x04 {
                        t.status = 0x02;
                    } else {
                        t.wakeup_count += 1;
                    }
                    t.wakeup_count as i64 as u64
                } else {
                    (-1i64) as u64
                }
            }
            0x3C => 0x01FF_FFE0, // InitMainThread -> stack pointer
            0x3D => 0x0100_0000, // InitHeap -> heap base
            0x3E => 0x01FC_0000, // EndOfHeap
            0x40 => {
                // CreateSema(ee_sema_t *param)
                let p = args[0];
                let count = read_ram_u32(mem, p) as i32;
                let max_count = read_ram_u32(mem, p.wrapping_add(4)) as i32;
                let init_count = read_ram_u32(mem, p.wrapping_add(8)) as i32;
                let attr = read_ram_u32(mem, p.wrapping_add(16));
                let option = read_ram_u32(mem, p.wrapping_add(20));
                let id = (self.semas.len() as i32) + 1;
                let start = if init_count != 0 { init_count } else { count };
                self.semas.push(EeSema {
                    id,
                    count: start,
                    max_count: max_count.max(start).max(1),
                    init_count,
                    attr,
                    option,
                    active: true,
                });
                id as i64 as u64
            }
            0x41 => {
                // DeleteSema(sid)
                if let Some(s) = self.find_sema_mut(args[0] as i32) {
                    s.active = false;
                    s.id as i64 as u64
                } else {
                    (-1i64) as u64
                }
            }
            0x42 | 0x43 => {
                // SignalSema / iSignalSema(sid)
                if let Some(s) = self.find_sema_mut(args[0] as i32) {
                    if s.count < s.max_count {
                        s.count += 1;
                    }
                    s.id as i64 as u64
                } else {
                    (-1i64) as u64
                }
            }
            0x44 => {
                // WaitSema(sid)
                if let Some(s) = self.find_sema_mut(args[0] as i32) {
                    if s.count > 0 {
                        s.count -= 1;
                    }
                    s.id as i64 as u64
                } else {
                    (-1i64) as u64
                }
            }
            0x45 | 0x46 => {
                // PollSema / iPollSema(sid)
                if let Some(s) = self.find_sema_mut(args[0] as i32) {
                    if s.count > 0 {
                        s.count -= 1;
                        s.id as i64 as u64
                    } else {
                        (-1i64) as u64
                    }
                } else {
                    (-1i64) as u64
                }
            }
            0x47 | 0x48 => {
                // ReferSemaStatus / iReferSemaStatus(sid, ee_sema_t *out)
                let sid = args[0] as i32;
                let out_ptr = args[1];
                if let Some(s) = self.semas.iter().find(|s| s.active && s.id == sid) {
                    write_ram_u32(mem, out_ptr, s.count as u32);
                    write_ram_u32(mem, out_ptr.wrapping_add(4), s.max_count as u32);
                    write_ram_u32(mem, out_ptr.wrapping_add(8), s.init_count as u32);
                    write_ram_u32(mem, out_ptr.wrapping_add(12), 0); // wait_threads
                    write_ram_u32(mem, out_ptr.wrapping_add(16), s.attr);
                    write_ram_u32(mem, out_ptr.wrapping_add(20), s.option);
                    s.id as i64 as u64
                } else {
                    (-1i64) as u64
                }
            }
            0x64 => 0, // FlushCache
            0x70 => {
                // GsPutIMR(imr)
                let prev = gs.priv_regs.imr;
                gs.priv_regs.imr = args[0] as u64;
                prev
            }
            0x71 => gs.priv_regs.imr, // GsGetIMR
            0x77 => {
                // SifSetDma(SifDmaTransfer_t *sdd, s32 len)
                // Each entry: { u32 src, u32 dest, u32 size, u32 attr } (16 bytes)
                let list_ptr = args[0];
                let count = (args[1] as i32).clamp(0, 32) as u32;
                for i in 0..count {
                    let base = list_ptr.wrapping_add(i * 16);
                    let src = read_ram_u32(mem, base) & 0x01FF_FFFF;
                    let dst = read_ram_u32(mem, base.wrapping_add(4)) & 0x001F_FFFF;
                    let size = read_ram_u32(mem, base.wrapping_add(8)) as usize;
                    let src_end = (src as usize).saturating_add(size);
                    let dst_end = (dst as usize).saturating_add(size);
                    if size > 0 && src_end <= MAIN_RAM_SIZE && dst_end <= IOP_RAM_SIZE {
                        let tmp = mem.ram()[src as usize..src_end].to_vec();
                        mem.iop_ram_mut()[dst as usize..dst_end].copy_from_slice(&tmp);
                    }
                }
                let id = self.next_sif_dma_id;
                self.next_sif_dma_id = self.next_sif_dma_id.wrapping_add(1).max(1);
                id as u64
            }
            0x78 => 0, // SifDmaStat -> 0 (transfer complete)
            0x79 => {
                // SifSetReg(register_num, register_value)
                let reg_num = args[0];
                let val = args[1];
                match reg_num {
                    1 => hw.sif.mscom = val,
                    2 => hw.sif.smcom = val,
                    3 => hw.sif.msflg |= val,
                    4 => hw.sif.smflg &= !val,
                    _ => self.sif_regs[(reg_num as usize) & 31] = val,
                }
                1
            }
            0x7A => {
                // SifGetReg(register_num)
                let reg_num = args[0];
                let val = match reg_num {
                    1 => hw.sif.mscom,
                    2 => hw.sif.smcom,
                    3 => hw.sif.msflg,
                    4 => hw.sif.smflg,
                    _ => self.sif_regs[(reg_num as usize) & 31],
                };
                val as u64
            }
            0x7F => MAIN_RAM_SIZE as u64, // GetMemorySize -> 32 MiB (0x0200_0000)
            _ => 0,
        };
        (ret, halt)
    }

    fn find_thread_mut(&mut self, id: i32) -> Option<&mut EeThread> {
        self.threads.iter_mut().find(|t| t.active && t.id == id)
    }

    fn find_sema_mut(&mut self, id: i32) -> Option<&mut EeSema> {
        self.semas.iter_mut().find(|s| s.active && s.id == id)
    }
}

#[inline]
fn read_ram_u32(mem: &MemoryMap, vaddr: u32) -> u32 {
    mem.read_u32_raw(resolve_ee_addr(vaddr))
}

#[inline]
fn write_ram_u32(mem: &mut MemoryMap, vaddr: u32, val: u32) {
    mem.write_u32_raw(resolve_ee_addr(vaddr), val);
}
