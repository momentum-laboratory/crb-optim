import pypulseq as pp
import numpy as np

def write_clinical_sequence(seq_defs, seq_fn, lims, type_s = 'scanner'):
    GAMMA_HZ = seq_defs["gamma_hz"]

    tp_sl = 1e-3  # duration of tipping pulse for sl
    td_sl = lims.rf_dead_time + lims.rf_ringdown_time  # delay between tip and sat pulse
    sl_time_per_sat = 2 * (tp_sl + td_sl)  # additional time of sl pulses for 1 sat pulse
    assert (seq_defs["trec"] >= sl_time_per_sat).all(), "DC too high for SL preparation pulses!"
    # print(td_sl,sl_time_per_sat)
    sl_pause_time = 250e-6

    # spoiler
    spoil_amp = 0.8 * lims.max_grad  # Hz/m
    rise_time = 1.0e-3  # spoiler rise time in seconds
    spoil_dur = 4500e-6 + rise_time  # complete spoiler duration in seconds

    gx_spoil, gy_spoil, gz_spoil = [
        pp.make_trapezoid(channel=c, system=lims, amplitude=spoil_amp, duration=spoil_dur, rise_time=rise_time)
        for c in ["x", "y", "z"]
    ]
    if type_s == 'scanner':
        sl_pause_time = sl_pause_time - lims.rf_dead_time - lims.rf_ringdown_time
    min_fa = 1

    pseudo_adc = pp.make_adc(num_samples=1, duration=1e-3)
    offsets_hz = seq_defs["offsets_ppm"] * seq_defs["freq"]  # convert from ppm to Hz

    phase_cycling = 50 / 180 * np.pi
    seq = pp.Sequence()

    # seq.add_block(pp.make_delay(15))

    for m, b1 in enumerate(seq_defs["b1pa"]):
        # reset accumulated phase
        accum_phase = 0

        # prep and set rf pulse
        flip_angle_sat = b1 * GAMMA_HZ * 2 * np.pi * seq_defs["tp"]
        sat_pulse = pp.make_block_pulse(flip_angle=flip_angle_sat, duration=seq_defs["tp"], freq_offset=offsets_hz[m],
                                        system=lims)
        accum_phase = np.mod(offsets_hz[m] * 2 * np.pi * seq_defs["tp"], 2 * np.pi)

        # prep spin lock pulses
        flip_angle_tip = np.arctan(b1 / (seq_defs["offsets_ppm"][m] * seq_defs["b0"] + 1e-8))
        pre_sl_pulse = pp.make_block_pulse(flip_angle=flip_angle_tip, duration=tp_sl, phase_offset=-(np.pi / 2),
                                           system=lims)
        post_sl_pulse = pp.make_block_pulse(flip_angle=flip_angle_tip, duration=tp_sl,
                                            phase_offset=accum_phase + (np.pi / 2), system=lims)

        # print(
        #     f"#{m + 1} / {len(offsets_hz)} : offset {offsets_hz[m] / seq_defs['freq']:.2f} ppm ({offsets_hz[m]:.3f} Hz), B1 {b1}, sat_FA {flip_angle_sat:.4f}")

        sat_pulse.freq_offset = offsets_hz[m]
        for n in range(seq_defs["n_pulses"][m]):
            pre_sl_pulse.phase_offset = pre_sl_pulse.phase_offset + phase_cycling
            sat_pulse.phase_offset = sat_pulse.phase_offset + phase_cycling
            post_sl_pulse.phase_offset = post_sl_pulse.phase_offset + phase_cycling
            # print(flip_angle_tip)

            if b1 == 0 or b1 < 1e-6:
                seq.add_block(pp.make_delay(seq_defs["tp"]))
                seq.add_block(pp.make_delay(sl_time_per_sat))
            else:
                if flip_angle_tip > min_fa/180*np.pi:
                    seq.add_block(pre_sl_pulse)
                    seq.add_block(pp.make_delay(sl_pause_time))
                else:
                    # print('here')
                    # print(flip_angle_tip)
                    seq.add_block(pp.make_delay(pp.calc_duration(pre_sl_pulse)+sl_pause_time))

                seq.add_block(sat_pulse)

                if flip_angle_tip > min_fa/180*np.pi:
                    seq.add_block(pp.make_delay(sl_pause_time))
                    seq.add_block(post_sl_pulse)
                else:
                    seq.add_block(pp.make_delay(pp.calc_duration(post_sl_pulse)+sl_pause_time))

                if n < seq_defs["n_pulses"][m] - 1:
                    seq.add_block(pp.make_delay(seq_defs["td"] - sl_time_per_sat))

        if type_s == 'scanner':
            seq.add_block(pp.make_delay(100e-6)) # hardware related delay

        if seq_defs["spoiling"]:
            seq.add_block(gx_spoil, gy_spoil, gz_spoil)
            if type_s == 'scanner':
                seq.add_block(pp.make_delay(100e-6)) # hardware related delay

        # readout sequence
        if type_s == 'scanner':
            seq.add_block(pseudo_adc)
            readout_time = pp.calc_duration(pseudo_adc)
        else:
            n_shots = 45
            tr1 = 28.370e-3
            tp1 = 2e-3
            tpause = tr1 - tp1
            fa1 = 15 * np.pi / 180
            flip_pulse = pp.make_block_pulse(flip_angle=fa1, duration=tp1)
            relax_time_readout = pp.make_delay(tpause)
            # readout_time = n_shots * (tp1 + tpause) + tp1
            # seq.add_block(pp.make_delay(readout_time))
            for ii in range(n_shots):
                seq.add_block(flip_pulse)
                seq.add_block(relax_time_readout)

                if ii == 0:
                    seq.add_block(pseudo_adc)

            # readout_time = n_shots * (tp1 + tpause) + tp1
            readout_time = 1e-3
            

        # add delay
        if m < len(seq_defs["b1pa"]) - 1:
            seq.add_block(pp.make_delay(seq_defs["trec"][m]-readout_time))

    def_fields = seq_defs.keys()
    for field in def_fields:
        seq.set_definition(field, seq_defs[field])
    # seq.version_revision = 1 #compatibility with Matlab CEST-MRF code

    seq.write(seq_fn)



def write_preclinical_sequence(seq_defs: dict = None,
                   seq_fn: str = 'protocol.seq'):
    '''
    Create sequence for CEST
    :param seq_defs: sequence definitions
    :param seq_fn: sequence filename
    :return: sequence object
    '''

    # >>> Gradients and scanner limits - see pulseq doc for more info
    # Mostly relevant for clinical scanners
    # lims =  mr.opts('MaxGrad',30,'GradUnit','mT/m',...
    #     'MaxSlew',100,'SlewUnit','T/m/s', ...
    #     'rfRingdownTime', 50e-6, 'rfDeadTime', 200e-6, 'rfRasterTime',1e-6)
    # <<<

    # gamma
    gyroRatio_hz  = 42.5764           # for H [Hz/uT]
    gyroRatio_rad = gyroRatio_hz * 2 *np.pi  # [rad/uT]

    # This is the info for the 2d readout sequence. As gradients etc ar
    # simulated as delay, we can just add a delay afetr the imaging pulse for
    # simulation which has the same duration as the actual sequence
    # the flip angle of the readout sequence:
    imagingPulse = pp.make_block_pulse(60 * np.pi / 180, duration=2.1e-3)
    # =='system', lims== should be added for clinical scanners

    # the duration of the readout sequence:
    te = 20e-3
    imagingDelay = pp.make_delay(te)

    # init sequence
    # seq = SequenceSBB()
    seq = pp.Sequence()
    # seq = SequenceSBB(lims) for clinical scanners

    # M0 pulse if required
    # seq.add_block(pp.make_delay(seq_defs.Trec_M0)) # add a delay for m0
    # seq.add_block(imagingPulse)# add imaging block
    # seq.add_pseudo_ADC_block()    # additional feature of the SequenceSBB class
    # seq.add_block(imagingDelay)

    # Loop b1s
    for idx, B1 in enumerate(seq_defs['b1pa']):

        if idx > 0:  # add relaxtion block after first measurement
            seq.add_block(pp.make_delay(seq_defs['trec'][idx] - te))  # net recovery time

        # saturation pulse
        current_offset_ppm = seq_defs['offsets_ppm'][idx]
        current_offset_hz = seq_defs['offsets_ppm'][idx] * seq_defs['b0'] * gyroRatio_hz
        fa_sat = B1 * gyroRatio_rad * seq_defs['tp']  # flip angle of sat pulse

        # add pulses

        for n_p in range(seq_defs['n_pulses'][idx]):
            # If B1 is 0 simulate delay instead of a saturation pulse
            if B1 == 0:
                seq.add_block(pp.make_delay(seq_defs['tp']))  # net recovery time
            else:
                sat_pulse = pp.make_block_pulse(fa_sat, duration=seq_defs['tp'], freq_offset=current_offset_hz)
                # =='system', lims== should be added for clinical scanners
                seq.add_block(sat_pulse)
            # delay between pulses
            if n_p < seq_defs['n_pulses'][idx] - 1:
                seq.add_block(pp.make_delay(seq_defs['td']))
        # Spoiling
        # additional feature of the SequenceSBB class
        # seq.add_spoiler_gradients(lims)

        # Imaging pulse
        seq.add_block(imagingPulse)
        seq.add_block(imagingDelay)
        # seq.add_pseudo_ADC_block()  # additional feature of the SequenceSBB class
        pseudo_ADC = pp.make_adc(1, duration=1e-3)
        seq.add_block(pseudo_ADC)

    def_fields = seq_defs.keys()
    for field in def_fields:
        seq.set_definition(field, seq_defs[field])

    seq.version_revision = 1 #compatibility with Matlab CEST-MRF code
    seq.write(seq_fn)

    return seq

