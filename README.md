# Optimization of pulsed saturation transfer MR fingerprinting (ST MRF) acquisition using the Cramér-Rao bound and sequential quadratic programming

This code can be used to optimize pulsed ST MRF sequence parameters using the CRB as a loss function. It applies a fully numerical approach without any analytical gradient calculations, both for optimization and for CRB computation. The manuscript was accepted for publication in Magnetic Resonance in Medicine and is also available at: https://doi.org/10.48550/arXiv.2504.03298

## Table of Contents

* [Installation](#installation)
* [Usage](#usage)
* [License](#license)
* [Contact](#contact)

## Installation

The only requirement for this project is the [CEST MRI simulator](https://github.com/momentum-laboratory/molecular-mrf). After installation, the project is ready to use.

The only additional (optional) dependency is a rapid implementation of the dot-product matching metric implemented in JAX. To use it install JAX as follows (GPU recommended; CPU is also supported):

```bash
# GPU (CUDA 12)
pip install -U "jax[cuda12]"
# or CPU only
pip install -U jax
```

## Usage

For optimization, run `optimization_unified.py` with the following options:

```bash
options:
  -h, --help            show this help message and exit
  -M {preclinical,clinical}, --mode {preclinical,clinical}
                        Sequence & defaults mode
  -m {basin,b,sqp,s,random,r}, --method {basin,b,sqp,s,random,r}
  -s SEED, --seed SEED  Random seed used in basin-hopping and random initialization
  -l LEN, --len LEN     Sequence length
  -i ID, --id ID        Just postfix for log name
  -d DC, --dc DC        Duty cycle (used in clinical td formula)
  --sigma SIGMA         Std. dev. for CRB
  -r REG, --reg REG     Regularization for CRB if singular
  -n NAME, --name NAME  Name prefix for output files
  --normalize           Normalize variables
  --crb-normalize       Normalize CRB matrix 
  --num-workers NUM_WORKERS
                        Number of workers for dictionary generation
  -t TARGET, --target TARGET
                        mt (MT Lorentzian) | mtsl (MT  SuperLorentzian)| l-arg
  -e EPSILON, --epsilon EPSILON 
                        Epsilon that is used for a gradient approximation in the optimizer
  --hopsize HOPSIZE     Basin-hopping step size
  --demo-init           Use demo reference (see the paper) protocol as initialization
  --init-292            Use another previously established (see the paper) protocol as initialization
```

For example:

```bash
python optimization_unified.py --mode clinical -t l-arg --method b --len 8 --normalize --demo-init --crb-normalize
```

Optimization results are saved to a `.txt` file and can be parsed with regular expressions. An example parser is provided in `examples/parsing_example.ipynb`.

## Examples

The `examples` folder contains Jupyter notebooks that reproduce several figures from the paper.

## Data
Data are provided in `.mat` format and include masks and additional maps. The main files follow the naming pattern `X_Y_Z`, where:

* `X` = sequence length
* `Y` = sequence index
* `Z` = sequence type: `0` for CRB-optimized, `1` for initial (random)

Example: `8_1_1` → length 8, sequence #1, CRB-optimized.


## Extension

If you need to extend the optimization beyond the provided cases, you must specify your configuration defining the required setup and tissue parameters into `configs.py`, and implement its handling in `optimization_unified.py` in these lines:

```python
    if args.target == 'mt':
        assert args.mode != 'preclinical', 'mt not supported for preclinical, add a config with 7T'
        cfg_instance = ConfigBrain()
...
```
Also, modify the `generate_dictionary` function to support your pulse sequence, which must be added to the `src/sequence.py` file.

## License
This project is licensed under the [MIT License](LICENSE).

## Contact

If you have any questions or feedback, feel free to reach out:

* **Nikita Vladimirov**
* **Email:** [nikitav@mail.tau.ac.il](mailto:nikitav@mail.tau.ac.il)
