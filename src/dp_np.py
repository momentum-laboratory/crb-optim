from tqdm import tqdm
import numpy as np

def matrix_multiply(nb_data_slice, norm_dict):
    # (batch_size, n_iter) @ (n_iter, n_dict) -> (batch_size, n_dict)
    return nb_data_slice @ norm_dict

def compute_constraint(c_score, dict_values, map_values, step):
    """
    Broadcasted constraint:
      |dict_values - map_values| < step
    dict_values: (..., 1, n_dict) or (n_iter, 1, n_dict) per your prep
    map_values:  (..., n_iter) aligned for broadcasting
    """
    constraint = np.abs(dict_values - map_values) < step
    # Keep your original indexing semantics
    return c_score * constraint[:, :, 0].T

def matrices_multiply(nb_data_slice, norm_dict, r_dicts, maps, steps, slice_idx, dps, dps_indexes, temp):
    """
    nb_data_slice: (num_batches, batch_size, n_iter)
    norm_dict: (n_iter, n_dict)
    r_dicts: (n_restrict, n_iter, 1, n_dict) or compatible, or None
    maps: (n_restrict, num_batches, batch_size, n_iter, n_slices) or compatible, or None
    steps: (n_restrict,) or None
    dps: (n2d_pixels(+pad), n_slices)
    dps_indexes: (n2d_pixels(+pad), n_slices)
    temp: np.arange(batch_size)
    """
    for j in range(nb_data_slice.shape[0]):  # iterate batches
        cur_batch = nb_data_slice[j, ...]  # (batch_size, n_iter)

        if np.linalg.norm(cur_batch.reshape(-1)) < 1e-8:
            continue

        c_score = matrix_multiply(cur_batch, norm_dict)  # (batch_size, n_dict)

        if r_dicts is not None:
            for i in range(r_dicts.shape[0]):
                c_score = compute_constraint(
                    c_score,
                    r_dicts[i],                    # (n_iter, 1, n_dict)
                    maps[i][j, ..., slice_idx],    # (batch_size, n_iter)
                    steps[i]
                )

        # rows in the global flattened 2D plane that this batch fills
        batch_size = nb_data_slice.shape[1]
        idx_range = slice(j * batch_size, (j + 1) * batch_size)

        # argmax across dictionary axis -> best index per pixel
        best_idx = np.argmax(c_score, axis=1)  # (batch_size,)
        dps_indexes[idx_range, slice_idx] = best_idx

        # gather best score per pixel using advanced indexing
        dps[idx_range, slice_idx] = c_score[temp, best_idx]

    return dps, dps_indexes

def _dp_process_np(n_data_batched, norm_dict, slices_to_process, n2d_pixels, n_slices, restrict):
    dps = np.zeros((n2d_pixels, n_slices), dtype=np.float32)
    dps_indexes = np.zeros((n2d_pixels, n_slices), dtype=int)

    # per-batch row indices inside each slice (i.e., 0..batch_size-1)
    temp = np.arange(n_data_batched.shape[1])

    if restrict is not None:
        r_dicts = [v['dict'] for _, v in restrict.items()]
        maps = [v['map'] for _, v in restrict.items()]
        steps = [v['step'] for _, v in restrict.items()]

        r_dicts = np.stack(r_dicts, axis=0)
        maps = np.stack(maps, axis=0)
        steps = np.stack(steps, axis=0)
    else:
        r_dicts, maps, steps = None, None, None

    for i in tqdm(slices_to_process, desc="Processing slices"):
        dps, dps_indexes = matrices_multiply(
            n_data_batched[..., i], norm_dict, r_dicts, maps, steps, i, dps, dps_indexes, temp
        )

    return dps, dps_indexes

def dp_process(dictionary, data, cfg=None, n_slice='all', batch_size=256, restrict=None,
               M0_data=None, M0_dict=None, norm_type=None, do_norm=True):
    """
    Pure NumPy implementation of your DP pipeline.
    Shapes and steps follow your JAX version closely.
    """
    quant_maps = {}
    if n_slice == 'all':
        slices_to_process = np.arange(data.shape[-1])
    else:
        slices_to_process = [n_slice]

    n_iter, r_raw_data, c_raw_data, n_slices = data.shape
    data_flat = data.reshape((n_iter, r_raw_data * c_raw_data, n_slices), order='F')

    # Normalization
    if (M0_data is not None) and (M0_dict is not None):
        norm_dict = dictionary['sig'].T / (M0_dict + 1e-8)
        norm_data = data_flat / (M0_data.reshape((1, r_raw_data * c_raw_data, n_slices), order='F') + 1e-8)
        norm_dict = np.clip(norm_dict, None, 1)
        norm_data = np.clip(norm_data, None, 1)
    elif do_norm:
        # column-wise norm (axis=0) with ord=norm_type (None -> 2-norm)
        dict_norms = np.linalg.norm(dictionary['sig'].T, axis=0, keepdims=True, ord=norm_type) + 1e-8
        data_norms = np.linalg.norm(data_flat, axis=0, keepdims=True, ord=norm_type) + 1e-8
        norm_dict = dictionary['sig'].T / dict_norms
        norm_data = data_flat / data_norms
    else:
        norm_dict = dictionary['sig'].T
        norm_data = data_flat

    norm_dict = norm_dict.astype(np.float32)

    # Prepare restrictions (reshape for broadcasting later)
    if restrict is not None:
        for k, v in restrict.items():
            restrict[k]['map'] = v['map'].reshape((r_raw_data * c_raw_data, n_slices), order='F')
            restrict[k]['dict'] = v['dict'][:, np.newaxis, :]  # (n_iter, 1, n_dict)

    # Batchify pixels
    num_batches = int(np.ceil(norm_data.shape[1] / batch_size))
    padding = num_batches * batch_size - norm_data.shape[1]

    if padding > 0:
        norm_data = np.pad(norm_data, ((0, 0), (0, padding), (0, 0)), mode='constant', constant_values=0)

    # (n_iter, Npix(+pad), n_slices) -> (num_batches, batch_size, n_iter, n_slices)
    n_data_batched = norm_data.reshape(-1, num_batches, batch_size, n_slices).astype(np.float32)
    n_data_batched = np.transpose(n_data_batched, (1, 2, 0, 3))

    # Restriction maps reshaped to match batches
    if restrict is not None:
        for k, v in restrict.items():
            if padding > 0:
                v['map'] = np.pad(v['map'], ((0, padding), (0, 0)), mode='constant', constant_values=0)
            restrict[k]['map'] = v['map'].reshape(-1, num_batches, batch_size, n_slices)
            restrict[k]['map'] = np.transpose(restrict[k]['map'], (1, 2, 0, 3))

    # Core DP
    n2d_pixels = r_raw_data * c_raw_data
    dps, dps_indexes = _dp_process_np(
        n_data_batched, norm_dict, slices_to_process, n2d_pixels + padding, n_slices, restrict
    )

    # Unpad and reshape back to (R, C, S)
    dps = dps[:n2d_pixels, :].reshape(r_raw_data, c_raw_data, n_slices, order='F')
    dps_indexes = dps_indexes[:n2d_pixels, :].reshape(r_raw_data, c_raw_data, n_slices, order='F')

    # Collect maps
    quant_maps['dp'] = dps
    quant_maps['dps_indexes'] = dps_indexes
    quant_maps['t1w'] = dictionary['t1w'].flatten()[dps_indexes.astype(int)]
    quant_maps['t2w'] = dictionary['t2w'].flatten()[dps_indexes.astype(int)]

    if 'fs_0' in dictionary and dictionary['fs_0'].shape[1] > 1:
        quant_maps['fs'] = dictionary['fs_0'].flatten()[dps_indexes.astype(int)]
        quant_maps['ksw'] = dictionary['ksw_0'].flatten()[dps_indexes.astype(int)]

    if 'fm' in dictionary and dictionary['fm'].shape[1] > 1:
        quant_maps['fm'] = dictionary['fm'].flatten()[dps_indexes.astype(int)]
        quant_maps['kss'] = dictionary['kss'].flatten()[dps_indexes.astype(int)]

    if 'rel_b1' in dictionary and dictionary['rel_b1'].shape[1] > 1:
        quant_maps['rel_b1'] = dictionary['rel_b1'].flatten()[dps_indexes.astype(int)]

    if 'b0_inhom' in dictionary and dictionary['b0_inhom'].shape[1] > 1:
        quant_maps['b0_inhom'] = dictionary['b0_inhom'].flatten()[dps_indexes.astype(int)]

    if 't2star' in dictionary and dictionary['t2star'].shape[1] > 1 and cfg is not None:
        t2star = dictionary['t2star'].flatten()[dps_indexes.astype(int)] + 1e-6
        t2dash = 1.0 / (1.0 / t2star - 1.0 / quant_maps['t2w'])
        db0 = 1.0 / t2dash / (cfg['gamma']) / cfg['b0']
        quant_maps['t2star'] = t2star
        quant_maps['t2dash'] = t2dash
        quant_maps['db0'] = db0

    if 't2dash' in dictionary and dictionary['t2dash'].shape[1] > 1:
        quant_maps['t2dash'] = dictionary['t2dash'].flatten()[dps_indexes.astype(int)]

    return quant_maps
