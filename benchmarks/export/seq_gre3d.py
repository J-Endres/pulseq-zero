"""3D RF-spoiled gradient echo (FLASH) with slab-selective sinc excitation.

Built like the PyPulseq ``write_gre.py`` example, with a second phase-encoding
(partition) loop and labels. Every TR gets its own phase-encoding and rewinder
trapezoids, so the sequence has many unique events, as real 3D scans do.
"""
import math

import numpy as np


def build(pp, Nx=256, Ny=192, Nz=96):
    fov = np.array([256e-3, 192e-3, 192e-3])
    alpha = 8
    slab_thickness = fov[2]
    TR = 8e-3
    TE = 3.5e-3
    rf_spoiling_inc = 117

    system = pp.Opts(
        max_grad=28, grad_unit='mT/m', max_slew=150, slew_unit='T/m/s',
        rf_ringdown_time=20e-6, rf_dead_time=100e-6, adc_dead_time=10e-6,
    )
    seq = pp.Sequence(system)

    rf, gz, _ = pp.make_sinc_pulse(
        flip_angle=alpha * math.pi / 180, duration=1e-3, slice_thickness=slab_thickness,
        apodization=0.42, time_bw_product=4, system=system, return_gz=True,
        delay=system.rf_dead_time, use='excitation',
    )
    deltak = 1 / fov
    gx = pp.make_trapezoid(channel='x', flat_area=Nx * deltak[0], flat_time=2.56e-3, system=system)
    adc = pp.make_adc(num_samples=Nx, duration=gx.flat_time, delay=gx.rise_time, system=system)
    gx_pre = pp.make_trapezoid(channel='x', area=-gx.area / 2, duration=1e-3, system=system)
    gz_reph_area = -gz.area / 2
    gx_spoil = pp.make_trapezoid(channel='x', area=2 * Nx * deltak[0], system=system)
    pe_dur = pp.calc_duration(gx_pre)

    delay_TE = math.ceil(
        (TE - (pp.calc_duration(gz, rf) - pp.calc_rf_center(rf)[0] - rf.delay)
         - pe_dur - pp.calc_duration(gx) / 2) / seq.grad_raster_time
    ) * seq.grad_raster_time
    delay_TR = math.ceil(
        (TR - pp.calc_duration(gz, rf) - pe_dur - pp.calc_duration(gx) - delay_TE)
        / seq.grad_raster_time
    ) * seq.grad_raster_time
    assert delay_TE >= 0 and delay_TR >= max(pp.calc_duration(gx_spoil), pe_dur)

    areas_y = (np.arange(Ny) - Ny / 2) * deltak[1]
    areas_z = (np.arange(Nz) - Nz / 2) * deltak[2]

    rf_phase = 0
    rf_inc = 0
    for iz in range(Nz):
        seq.add_block(pp.make_label(type='SET', label='PAR', value=iz))
        for iy in range(Ny):
            rf.phase_offset = rf_phase / 180 * np.pi
            adc.phase_offset = rf_phase / 180 * np.pi
            rf_inc = divmod(rf_inc + rf_spoiling_inc, 360.0)[1]
            rf_phase = divmod(rf_phase + rf_inc, 360.0)[1]

            seq.add_block(rf, gz)
            gy_pre = pp.make_trapezoid(channel='y', area=areas_y[iy], duration=pe_dur, system=system)
            gz_pre = pp.make_trapezoid(channel='z', area=areas_z[iz] + gz_reph_area, duration=pe_dur, system=system)
            seq.add_block(gx_pre, gy_pre, gz_pre, pp.make_label(type='SET', label='LIN', value=iy))
            seq.add_block(pp.make_delay(delay_TE))
            seq.add_block(gx, adc)
            gy_re = pp.make_trapezoid(channel='y', area=-areas_y[iy], duration=pe_dur, system=system)
            gz_re = pp.make_trapezoid(channel='z', area=-areas_z[iz], duration=pe_dur, system=system)
            seq.add_block(pp.make_delay(delay_TR), gx_spoil, gy_re, gz_re)

    seq.set_definition('FOV', list(fov))
    seq.set_definition('Name', 'gre3d')
    return seq
