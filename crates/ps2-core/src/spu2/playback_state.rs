//! PS2S v2 stores the state of the next sample, excluding audio already
//! delivered to the host. RAM can change while a decoded block is playing.

use super::{ADMA_FIFO_CAPACITY, AdsrPhase, IOP_CYCLES_PER_SAMPLE, Spu2};
use crate::error::{CoreError, CoreResult};
use crate::savestate::{Reader, Writer};

impl Spu2 {
    pub(crate) fn write_playback(&self, w: &mut Writer) {
        w.u32(self.sample_cycle_accum);
        for core in &self.cores {
            w.u16(core.mmix);
            w.u32(core.vmix_l);
            w.u32(core.vmix_r);
            w.u32(core.endx);
            w.i16(core.adma_vol_l);
            w.i16(core.adma_vol_r);
            w.u32(core.adma_fifo.len() as u32);
            for &(left, right) in &core.adma_fifo {
                w.i16(left);
                w.i16(right);
            }
            for v in &core.voices {
                w.i16(v.cur_vol_l as i16);
                w.i16(v.cur_vol_r as i16);
                w.u32(v.vol_cnt_l);
                w.u32(v.vol_cnt_r);
                w.bool(v.releasing);
                w.u8(match v.adsr_phase {
                    AdsrPhase::Off => 0,
                    AdsrPhase::Attack => 1,
                    AdsrPhase::Decay => 2,
                    AdsrPhase::Sustain => 3,
                    AdsrPhase::Release => 4,
                });
                w.u32(v.adsr_counter);
                w.u16(v.env_level as u16);
                w.u32(v.phase);
                w.i16(v.prev_tail);
                w.u8(v.block_flags);
                w.i16(v.prev1 as i16);
                w.i16(v.prev2 as i16);
                for sample in v.decoded {
                    w.i16(sample);
                }
            }
        }
    }

    pub(crate) fn read_playback(&mut self, r: &mut Reader<'_>) -> CoreResult<()> {
        self.sample_cycle_accum = r.u32()?;
        if self.sample_cycle_accum >= IOP_CYCLES_PER_SAMPLE {
            return Err(CoreError::InvalidSaveState("invalid SPU2 sample clock"));
        }
        for core in &mut self.cores {
            core.mmix = r.u16()?;
            core.vmix_l = r.u32()?;
            core.vmix_r = r.u32()?;
            core.endx = r.u32()?;
            core.adma_vol_l = r.i16()?;
            core.adma_vol_r = r.i16()?;
            let len = r.u32()? as usize;
            if len > ADMA_FIFO_CAPACITY {
                return Err(CoreError::InvalidSaveState("SPU2 DMA queue too long"));
            }
            for _ in 0..len {
                core.adma_fifo.push_back((r.i16()?, r.i16()?));
            }
            for v in &mut core.voices {
                v.cur_vol_l = i32::from(r.i16()?);
                v.cur_vol_r = i32::from(r.i16()?);
                v.vol_cnt_l = r.u32()?;
                v.vol_cnt_r = r.u32()?;
                v.releasing = r.bool()?;
                v.adsr_phase = match r.u8()? {
                    0 => AdsrPhase::Off,
                    1 => AdsrPhase::Attack,
                    2 => AdsrPhase::Decay,
                    3 => AdsrPhase::Sustain,
                    4 => AdsrPhase::Release,
                    _ => return Err(CoreError::InvalidSaveState("invalid SPU2 ADSR phase")),
                };
                v.adsr_counter = r.u32()?;
                v.env_level = i32::from(r.u16()?);
                v.phase = r.u32()?;
                if v.env_level > 0x7fff || v.phase >= 28 << 12 {
                    return Err(CoreError::InvalidSaveState("invalid SPU2 voice state"));
                }
                // Older snapshots retained the last envelope after ADPCM end.
                if !v.active {
                    v.env_level = 0;
                }
                v.prev_tail = r.i16()?;
                v.block_flags = r.u8()?;
                v.prev1 = i32::from(r.i16()?);
                v.prev2 = i32::from(r.i16()?);
                for sample in &mut v.decoded {
                    *sample = r.i16()?;
                }
            }
        }
        Ok(())
    }
}
