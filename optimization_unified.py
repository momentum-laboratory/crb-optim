
import argparse
import os
import sys
from copy import deepcopy
from typing import Any, Callable, Dict, Optional, Tuple

import numpy as np
import pypulseq as pp
from scipy.optimize import basinhopping, minimize

# Both sequence writers & configs are available; we choose at runtime.
from src.sequence import write_preclinical_sequence, write_clinical_sequence
from src.configs import ConfigBrain, ConfigPhantom, ConfigPhantom7T, ConfigBrainSL
from cest_mrf.dictionary.generation import generate_mrf_cest_dictionary
from cest_mrf.write_scenario import write_yaml_dict
from src.crlb import crb_calc

# Numpy legacy aliases
np.int = int
np.float = float

# ===== Constants and defaults (shared) =====
TOL = 1e-6
FTOL = 1e-6
EPS = 0.1
MAXITER = 200
BASIN_ITER = 100
BASIN_STEPSIZE = 0.1

# Limits
B1MIN   = 0.0
B1MAX   = 4.0
TSATMIN = 2.5
TSATMAX = 5.0
PPMMIN  = 10.0
PPMMAX  = 75.0

# Demo inits
DEMO_B1  = np.array([2, 2, 1.7, 1.5, 1.2, 1.2, 3, 0.5, 3, 1, 2.2, 3.2, 1.5, 0.7, 1.5, 2.2, 2.5, 1.2, 3, 0.2, 1.5, 2.5, 0.7, 4,
                      3.2, 3.5, 1.5, 2.7, 0.7, 0.5])
DEMO_PPM = np.array([8.0013, 5.99706, 5.99706, 9.99771, 9.99771, 9.99771, 8.0013,
                     5.99706, 8.0013, 13.9984, 13.9984, 9.99771, 5.99706, 9.99771,
                     8.0013, 5.99706, 8.0013, 9.99771, 13.9984, 13.9984, 5.99706, 8.0013,
                     13.9984, 5.99706, 13.9984, 13.9984, 13.9984, 8.0013, 9.99771, 8.0013])
# add ref
B1_292  = np.array([0.41, 1.81, 1.80, 2.99, 1.90, 0.06, 0.07, 2.02, 0.12, 0.06])
PPM_292 = np.array([53.13, 24.29, 24.42, 14.77, 23.33, 70.70, 70.49, 22.13, 67.03, 71.02])

# Variables setup (will be adjusted by target)
VAR_LIMS = [[B1MIN, B1MAX]]
VAR_LABELS = ['B1']

TARGET_DEFAULT = 'mt'  # 'mt' or 'l-arg' or 'mtsl'
if TARGET_DEFAULT == 'mt':
    VAR_LIMS = [[B1MIN, B1MAX], [PPMMIN, PPMMAX]]
    VAR_LABELS = ['B1', 'PPM']

DC_DEFAULT = 0.5
NUM_WORKERS_DEFAULT = 18
SIGMA_DEFAULT = 0.0001
REG_DEFAULT = 0.1

# ===== Mode-specific knobs (only difference between original files) =====
# We support two modes:
#   - 'preclinical': uses write_preclinical_sequence and simple defs
#   - 'clinical'   : uses write_clinical_sequence with pp.Opts limits and different tp/td defaults
def get_mode_spec(mode: str) -> Dict[str, Any]:
    mode = mode.lower()
    if mode not in ('preclinical', 'clinical'):
        raise ValueError(f"Unknown mode: {mode}")
    if mode == 'preclinical':
        return {
            'name': 'preclinical',
            'tp_default': 3.0,             # s
            'td_formula': lambda tp: 0.0,  # s
            'tsat_default': 3.0,
            'n_pulses_default': 1,
            'write_seq': 'preclinical',    # selector
        }
    else:
        return {
            'name': 'clinical',
            'tp_default': 100e-3,                               # s
            'td_formula': lambda tp: tp / DC_DEFAULT - tp,      # s
            'tsat_default': 2.5,
            'n_pulses_default': 13,
            'write_seq': 'clinical',
        }

# ===== Shared helpers (merged) =====
def generate_initial_guess(len_x: int, normalize: bool = True, demo_init: bool = False, init_292: bool = False) -> np.ndarray:
    assert not (demo_init and init_292), "demo_init and init_292 are mutually exclusive"
    global VAR_LIMS
    new_lims = []
    if demo_init:
        for label in VAR_LABELS:
            if label.lower() == 'b1':
                new_lims.append([B1MIN, B1MAX])
            elif label.lower() == 'ppm':
                new_lims.append([5.0, PPMMAX])
        VAR_LIMS = new_lims

    x0 = []
    for lims, label in zip(VAR_LIMS, VAR_LABELS):
        if not demo_init and not init_292:
            var = np.random.uniform(low=0.0, high=1.0, size=(len_x,)) if normalize else np.random.uniform(low=lims[0], high=lims[1], size=(len_x,))
        elif init_292:
            assert len_x <= len(B1_292), f'292 init only up to len {len(B1_292)}'
            var = B1_292[:len_x] if label.lower() == 'b1' else PPM_292[:len_x]
        else:
            assert len_x <= len(DEMO_B1), 'demo_init only up to len 30'
            var = DEMO_B1[:len_x] if label.lower() == 'b1' else DEMO_PPM[:len_x]

        if normalize:
            var = (var - lims[0]) / (lims[1] - lims[0])
        x0.append(var)
    return np.concatenate(x0)

def generate_bounds(len_x: int, normalize: bool = True) -> Tuple[Tuple[float, float], ...]:
    if normalize:
        return tuple((0.0, 1.0) for _ in range(len_x * len(VAR_LIMS)))
    bounds = []
    for lim in VAR_LIMS:
        bounds.extend([tuple(lim)] * len_x)
    return tuple(bounds)

def print_value(x: np.ndarray, label: str, normalize: bool = True) -> None:
    x_reshaped = x.reshape(len(VAR_LIMS), -1)
    x_values = []
    for i, lims in enumerate(VAR_LIMS):
        var = x_reshaped[i]
        if normalize:
            var = var * (lims[1] - lims[0]) + lims[0]
        print(f"{VAR_LABELS[i]}: {var}")
        x_values.append(var)
    x_combined = np.concatenate(x_values)
    print(f'{label} {x_combined.tolist()}')

def generate_dictionary(cfg: Dict[str, Any], defs: Optional[Dict[str, Any]] = None,
                        output_f: Optional[str] = None, equals: Optional[Any] = None,
                        mode_spec: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    # Filenames
    yaml_fn = cfg['yaml_fn']
    seq_fn  = cfg['seq_fn']
    dict_fn = cfg['dict_fn']
    if output_f is not None:
        yaml_fn = os.path.join(output_f, yaml_fn)
        seq_fn  = os.path.join(output_f, seq_fn)
        dict_fn = os.path.join(output_f, dict_fn)

    # Write scenario
    write_yaml_dict(cfg, yaml_fn)

    # Write sequence (mode-dependent)
    if defs is not None and mode_spec is not None:
        if mode_spec['write_seq'] == 'preclinical':
            defs['b0'] = cfg['b0']
            write_preclinical_sequence(seq_defs=defs, seq_fn=seq_fn)
        else:
            # clinical uses hardware limits and explicit gamma/freq/b0
            lims = pp.Opts(
                max_grad=40, grad_unit="mT/m",
                max_slew=130, slew_unit="T/m/s",
                rf_ringdown_time=30e-6,
                rf_dead_time=100e-6,
                rf_raster_time=1e-6,
                gamma=cfg['gamma'] / (2 * np.pi) * 1e6,
            )
            defs["gamma_hz"] = lims.gamma * 1e-6  # Hz/uT
            defs["freq"]     = cfg['freq']        # MHz
            defs['b0']       = defs['freq'] / defs["gamma_hz"]
            write_clinical_sequence(seq_defs=defs, seq_fn=seq_fn, lims=lims, type_s='simulation')

    # Dictionary
    dictionary = generate_mrf_cest_dictionary(
        seq_fn=seq_fn, param_fn=yaml_fn, dict_fn=dict_fn,
        num_workers=cfg['num_workers'], axes='xy', equals=equals, shuffle=cfg['shuffle']
    )
    print(f"Dictionary simulation and preparation completed. Dictionary saved to {dict_fn}.")
    return dictionary

def crb_target_function(cfg: Dict[str, Any], mode_spec: Dict[str, Any],
                        normalize_vars: bool = True, normalize_crb: bool = True,
                        sigma: float = 0.0001, reg: float = 0.1) -> Callable[[np.ndarray], float]:
    def f(x: np.ndarray, num_workers: Optional[int] = None) -> float:
        if num_workers is not None:
            cfg['num_workers'] = num_workers

        x_reshaped = x.reshape(len(VAR_LIMS), -1)
        defs: Dict[str, Any] = {}
        defs['num_meas'] = len(x_reshaped[0])

        # Scale vars
        if normalize_vars:
            x_scaled = []
            for i, lims in enumerate(VAR_LIMS):
                var = x_reshaped[i] * (lims[1] - lims[0]) + lims[0]
                x_scaled.append(var)
            x_scaled = np.stack(x_scaled)
            if len(x_scaled.shape) == 1:
                x_scaled = np.expand_dims(x_scaled, axis=0)
        else:
            x_scaled = x_reshaped

        # Sequence defs (mode-specific defaults)
        tp = mode_spec['tp_default']
        td = mode_spec['td_formula'](tp)
        defs['tp'] = tp
        defs['td'] = td

        if 'Tsat' in VAR_LABELS:
            tsat_idx = VAR_LABELS.index('Tsat')
            Tsat = x_scaled[tsat_idx]
            Tsat = np.clip(Tsat, TSATMIN, TSATMAX)
            defs['tsat'] = Tsat
            defs['n_pulses'] = [int(np.round(Tsat / (defs['tp'] + defs['td'])))]
        else:
            defs['tsat'] = mode_spec['tsat_default']
            defs['n_pulses'] = np.ones(defs["num_meas"], dtype=int) * mode_spec['n_pulses_default']


        if 'B1' in VAR_LABELS:
            b1 = x_scaled[VAR_LABELS.index('B1')]
            b1 = np.clip(b1, B1MIN, B1MAX)
            defs['b1pa'] = b1
        else:
            defs['b1pa'] = np.ones(defs["num_meas"]) * 1.0

        if 'PPM' in VAR_LABELS:
            ppm = x_scaled[VAR_LABELS.index('PPM')]
            ppm = np.clip(ppm, PPMMIN, PPMMAX)
            defs['offsets_ppm'] = ppm
        else:
            defs['offsets_ppm'] = np.ones(defs["num_meas"]) * 3.0

        defs['trec']     = np.ones(defs["num_meas"]) * 1.0
        defs['spoiling'] = True

        # Dictionary & CRB
        dictionary = generate_dictionary(cfg, defs=defs, mode_spec=mode_spec)
        signals = dictionary.pop('sig', None)
        if signals is None:
            raise ValueError("Signals not found in dictionary.")
        signals = signals / np.linalg.norm(signals, axis=1, keepdims=True)
        dictionary.pop('lineshape', None)

        CRB, diff_vars = crb_calc(dictionary=dictionary, signals=signals, sigma=sigma,
                                  norm=normalize_crb, reg=reg)
        mCRB = np.mean(CRB, axis=0)

        print_value(x, 'Xk:', normalize=normalize_vars)
        print('Mean CRB matrix (estimation error):')
        crb_values = [np.sqrt(np.abs(mCRB[i, i])) * 100 for i in range(mCRB.shape[0])]
        print(crb_values)

        mCRB_subset = mCRB[-2:, -2:]
        tv = float(np.trace(mCRB_subset))
        print(f"Current target value {tv}")
        return tv
    return f

def minimize_optimization(target_func: Callable[[np.ndarray], float],
                          x0: np.ndarray, bounds: Tuple[Tuple[float, float], ...]) -> minimize:
    return minimize(
        target_func, x0, method='SLSQP', bounds=bounds, tol=TOL,
        options={'disp': True, 'maxiter': MAXITER, 'ftol': FTOL, 'eps': EPS}
    )

def basinhopping_optimization(target_func: Callable[[np.ndarray], float],
                              x0: np.ndarray, bounds: Tuple[Tuple[float, float], ...],
                              seed: int) -> basinhopping:
    minimizer_kwargs = {
        'method': 'SLSQP',
        'bounds': bounds,
        'tol': TOL,
        'options': {'disp': True, 'maxiter': MAXITER, 'ftol': FTOL, 'eps': EPS}
    }
    return basinhopping(target_func, x0, minimizer_kwargs=minimizer_kwargs,
                        stepsize=BASIN_STEPSIZE, seed=seed, disp=True, niter=BASIN_ITER)

def random_optimization(cfg: Dict[str, Any], target_func: Callable[[np.ndarray], float],
                        len_x: int, n_random: int = 25, normalize_vars: bool = True):
    min_value = float('inf')
    best_x = None
    for i in range(n_random):
        print(f'Step {i + 1} of random initialization')
        x0 = generate_initial_guess(len_x, normalize=normalize_vars)
        y0 = target_func(x0)
        if y0 < min_value:
            print(f'New minimum found: {y0}')
            print_value(x0, 'x:', normalize=normalize_vars)
            min_value = y0
            best_x = np.copy(x0)
    if best_x is None:
        raise ValueError("Failed to find a suitable initial guess.")
    print_value(best_x, 'Initial guess:', normalize=normalize_vars)
    bounds = generate_bounds(len_x, normalize=normalize_vars)
    return basinhopping_optimization(target_func, best_x, bounds, seed=cfg.get('seed', 3022))

class RedirectStdoutToFile:
    def __init__(self, file_path: str):
        self._file_path = file_path
    def __enter__(self):
        self._original_stdout = sys.stdout
        self._file = open(self._file_path, 'w+')
        sys.stdout = self._file
    def __exit__(self, exc_type, exc_val, exc_tb):
        sys.stdout = self._original_stdout
        self._file.close()

def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Optimize MRF CEST parameters (unified clinical/preclinical).")
    parser.add_argument('-M', '--mode', choices=['preclinical', 'clinical'], default='clinical',
                        help='Sequence & defaults mode')
    parser.add_argument('-m', '--method', choices=['basin', 'b', 'sqp', 's', 'random', 'r'], default='basin')
    parser.add_argument('-s', '--seed', type=int, default=3022, help='Random seed used in basin-hopping and random initialization')
    parser.add_argument('-l', '--len', type=int, default=8, help='Sequence length')
    parser.add_argument('-i', '--id', type=int, default=1, help='Just postfix for log name')
    parser.add_argument('-d', '--dc', type=float, default=DC_DEFAULT, help='Duty cycle (used in clinical td formula)')
    parser.add_argument('--sigma', type=float, default=SIGMA_DEFAULT, help='Std. dev. for CRB')
    parser.add_argument('-r', '--reg', type=float, default=REG_DEFAULT, help='Regularization for CRB if singular')
    parser.add_argument('-n', '--name', type=str, default='opt_new', help='Name prefix for output files')
    parser.add_argument('--normalize', action='store_true', help='Normalize variables')
    parser.add_argument('--crb-normalize', action='store_true', help='Normalize CRB matrix')
    parser.add_argument('--num-workers', type=int, default=NUM_WORKERS_DEFAULT, help='Number of workers for dictionary generation')
    parser.add_argument('-t', '--target', type=str, default=TARGET_DEFAULT, help='mt | mtsl | l-arg')
    parser.add_argument('-e', '--epsilon', type=str, default=EPS, help='Epsilon that is used for a gradient approximation in the optimizer')
    parser.add_argument('--hopsize', type=str, default=BASIN_STEPSIZE, help='Basin-hopping step size')
    parser.add_argument('--demo-init', action='store_true', help='Use demo reference (see the paper) protocol as initialization')
    parser.add_argument('--init-292', action='store_true', help='Use another previously established (see the paper) protocol as initialization')
    return parser.parse_args()

def main():
    global VAR_LABELS, VAR_LIMS, EPS, BASIN_STEPSIZE, DC_DEFAULT
    args = parse_arguments()

    # Allow overriding duty cycle globally (clinical td uses it)
    DC_DEFAULT = args.dc

    mode_spec = get_mode_spec(args.mode)

    # Config selection by target (note: l-arg differs by mode in originals)
    print(f"Target: {args.target} | Mode: {args.mode}")
    if args.target == 'mt':
        assert args.mode != 'preclinical', 'mt not supported for preclinical, add config with 7T'
        cfg_instance = ConfigBrain()
        VAR_LIMS = [[B1MIN, B1MAX], [PPMMIN, PPMMAX]]
        VAR_LABELS = ['B1', 'PPM']
    elif args.target == 'mtsl':
        assert args.mode != 'preclinical', 'mtsl not supported for preclinical, add config with 7T'
        cfg_instance = ConfigBrainSL()
        VAR_LIMS = [[B1MIN, B1MAX], [PPMMIN, PPMMAX]]
        VAR_LABELS = ['B1', 'PPM']
    elif args.target == 'l-arg':
        cfg_instance = ConfigPhantom7T() if args.mode == 'preclinical' else ConfigPhantom()
        VAR_LIMS = [[B1MIN, B1MAX]]
        VAR_LABELS = ['B1']
    else:
        raise ValueError(f"Unknown target: {args.target}")

    cfg = deepcopy(cfg_instance.cfg)
    cfg['yaml_fn'] = f'scenario_len{args.len}_seed{args.seed}_method{args.method}_DC{args.dc}_{args.name}_{args.mode}.yaml'
    cfg['seq_fn']  = f'acq_protocol_opt_len{args.len}_seed{args.seed}_method{args.method}_DC{args.dc}_{args.name}_{args.mode}.seq'
    cfg['dict_fn'] = f'dict_len{args.len}_seed{args.seed}_method{args.method}_DC{args.dc}_{args.name}_{args.mode}.mat'
    cfg['seed'] = args.seed
    cfg['num_workers'] = args.num_workers

    EPS = float(args.epsilon)
    BASIN_STEPSIZE = float(args.hopsize)
    
    target_func = crb_target_function(
        cfg, mode_spec,
        normalize_vars=args.normalize,
        normalize_crb=args.crb_normalize,
        sigma=args.sigma, reg=args.reg
    )

    log_file = f'len_{args.len}_of_{args.method}_seed{args.seed}_{args.id}_DC{args.dc}_{args.name}_{args.mode}.txt'
    print(f"Print log to {log_file}")

    with RedirectStdoutToFile(log_file):
        if args.method in ['basin', 'b']:
            print(f'Running basin-hopping optimization with seed {args.seed}')
            x0 = generate_initial_guess(args.len, normalize=args.normalize, demo_init=args.demo_init, init_292=args.init_292)
            bounds = generate_bounds(args.len, normalize=args.normalize)
            res = basinhopping_optimization(target_func, x0, bounds, seed=args.seed)
        elif args.method in ['sqp', 's']:
            print(f'Running SLSQP optimization with seed {args.seed}')
            x0 = generate_initial_guess(args.len, normalize=args.normalize, demo_init=args.demo_init, init_292=args.init_292)
            bounds = generate_bounds(args.len, normalize=args.normalize)
            res = minimize_optimization(target_func, x0, bounds)
        elif args.method in ['random', 'r']:
            print(f'Running random + basin-hopping optimization with seed {args.seed}')
            res = random_optimization(cfg, target_func, args.len, n_random=25, normalize_vars=args.normalize)
        else:
            raise ValueError(f"Unknown optimization method: {args.method}")

        print(f"Optimization Result: {res.x}")
        if hasattr(res, 'message'):
            print(f"Message: {res.message}")

if __name__ == "__main__":
    main()
