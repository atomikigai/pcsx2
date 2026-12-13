//! PS2S v4. A field boundary may fall inside an MPEG slice or a DMA chain.
//! Keep the mounted disc, host handles and compatibility settings out of the snapshot.
use super::{CoreError, CoreResult, Ps2Machine, Reader, Writer};

pub(super) fn write(machine: &Ps2Machine, w: &mut Writer) {
    let ipu = &machine.hw.ipu;
    w.bytes_raw(&Vec::from(ipu.in_bytes.clone()));
    w.u32(ipu.out_qwords.len() as u32);
    for &qw in &ipu.out_qwords {
        w.u128(qw);
    }
    w.u8(ipu.bit_pos as u8);
    w.u8(ipu.bclr_skip_bits as u8);
    w.u32(ipu.cmd_result);
    w.opt_u32(ipu.pending_cmd);
    w.u32(ipu.ctrl);
    w.u8(ipu.cbp);
    w.bool(ipu.ecd);
    w.bool(ipu.scd);
    w.u16(ipu.th0);
    w.u16(ipu.th1);
    for pred in ipu.dc_pred {
        w.i32(pred);
    }
    w.buf.extend_from_slice(&ipu.iq_intra);
    w.buf.extend_from_slice(&ipu.iq_non_intra);
    w.buf.extend_from_slice(&ipu.vq_clut);
    w.u64(ipu.cmds_exec);
    w.bool(machine.dmac.to_ipu_end);
    w.bool(machine.dmac.sif0_end);
    let sif = &machine.hw.sif;
    for fifo in [&sif.sif0_fifo, &sif.sif1_fifo] {
        w.u32(fifo.len() as u32);
        for &word in fifo {
            w.u32(word);
        }
    }
    let cd = &machine.cdvd;
    w.u8(cd.n_cmd);
    w.u8(cd.s_cmd);
    w.u8(cd.error);
    w.u8(cd.intr_stat);
    w.u8(cd.status);
    w.u8(cd.sticky_status);
    w.bool(cd.irq_pending);
    w.u32(cd.current_lba);
    for queue in [&cd.n_params, &cd.s_params, &cd.s_result, &cd.read_buffer] {
        let (head, tail) = queue.as_slices();
        w.u32(queue.len() as u32);
        w.buf.extend_from_slice(head);
        w.buf.extend_from_slice(tail);
    }
}

pub(super) fn read(machine: &mut Ps2Machine, r: &mut Reader<'_>) -> CoreResult<()> {
    let ipu = &mut machine.hw.ipu;
    ipu.in_bytes = r.bytes_raw()?.into();
    ipu.out_qwords.clear();
    for _ in 0..r.u32()? {
        ipu.out_qwords.push_back(r.u128()?);
    }
    ipu.bit_pos = r.u8()? as usize;
    ipu.bclr_skip_bits = r.u8()? as usize;
    if ipu.bit_pos > 7 || ipu.bclr_skip_bits > 127 {
        return Err(CoreError::InvalidSaveState("invalid IPU bit position"));
    }
    ipu.cmd_result = r.u32()?;
    ipu.pending_cmd = r.opt_u32()?;
    ipu.ctrl = r.u32()?;
    ipu.cbp = r.u8()?;
    ipu.ecd = r.bool()?;
    ipu.scd = r.bool()?;
    ipu.th0 = r.u16()?;
    ipu.th1 = r.u16()?;
    for pred in &mut ipu.dc_pred {
        *pred = r.i32()?;
    }
    ipu.iq_intra.copy_from_slice(r.take(64)?);
    ipu.iq_non_intra.copy_from_slice(r.take(64)?);
    ipu.vq_clut.copy_from_slice(r.take(32)?);
    ipu.cmds_exec = r.u64()?;
    machine.dmac.to_ipu_end = r.bool()?;
    machine.dmac.sif0_end = r.bool()?;
    let sif = &mut machine.hw.sif;
    for fifo in [&mut sif.sif0_fifo, &mut sif.sif1_fifo] {
        fifo.clear();
        for _ in 0..r.u32()? {
            fifo.push_back(r.u32()?);
        }
    }
    let cd = &mut machine.cdvd;
    cd.n_cmd = r.u8()?;
    cd.s_cmd = r.u8()?;
    cd.error = r.u8()?;
    cd.intr_stat = r.u8()?;
    cd.status = r.u8()?;
    cd.sticky_status = r.u8()?;
    cd.irq_pending = r.bool()?;
    cd.current_lba = r.u32()?;
    for queue in [
        &mut cd.n_params,
        &mut cd.s_params,
        &mut cd.s_result,
        &mut cd.read_buffer,
    ] {
        *queue = r.bytes_raw()?.into();
    }
    Ok(())
}
