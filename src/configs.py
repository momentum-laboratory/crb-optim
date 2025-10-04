import numpy as np


class Config:
    def get_config(self):
        return self.cfg
    

class ConfigBrain(Config):
    """
    Configuration class inheriting from ConfigBase, tailored for the MT scenario.
    """
    def __init__(self):
        config = {}
        config['yaml_fn'] = 'scenario_3T_mt.yaml'
        config['seq_fn'] = 'seq_3T_mt.seq'
        config['dict_fn'] = 'dict_3T_mt.mat'

        # Water_pool
        config['water_pool'] = {}
        config['water_pool']['t1'] = np.arange(800, 3600, 100) / 1000
        config['water_pool']['t1'] = config['water_pool']['t1'].tolist()  # vary t1
        config['water_pool']['t2'] = np.arange(10, 150, 10) / 1000
        config['water_pool']['t2'] = config['water_pool']['t2'].tolist()  # vary t2
        config['water_pool']['f'] = 1

        # MT_pool
        config['mt_pool'] = {}
        config['mt_pool']['t1'] = [1950 / 1000]  # seconds
        config['mt_pool']['t2'] = [40e-6]  # seconds
        config['mt_pool']['k'] = np.arange(5, 115, 5).tolist()
        config['mt_pool']['dw'] = -2
        config['mt_pool']['f'] = (np.arange(2e3, 30e3 + 2e3, 2e3) / 111e3).tolist()
        config['mt_pool']['lineshape'] = 'Lorentzian'

        # Magnetization parameters
        config['scale'] = 1
        config['reset_init_mag'] = 0

        # Scanner info
        config['b0'] = 3.0  # Tesla
        config['gamma'] = 267.5153  # rad / μT
        config['freq'] = config['b0'] * config['gamma']  / (2 * np.pi)  # MHz
        config['b0_inhom'] = 0
        config['rel_b1'] = 1

        # Additional info
        config['verbose'] = 0
        config['max_pulse_samples'] = 100
        config['num_workers'] = 12
        config['shuffle'] = True  

        self.cfg = config


class ConfigBrainSL(Config):
    """
    Configuration class inheriting from ConfigBase, tailored for the MT scenario.
    """
    def __init__(self):
        config = {}
        config['yaml_fn'] = 'scenario_3T_mt.yaml'
        config['seq_fn'] = 'seq_3T_mt.seq'
        config['dict_fn'] = 'dict_3T_mt.mat'

        # Water_pool
        config['water_pool'] = {}
        config['water_pool']['t1'] = np.arange(800, 3600, 100) / 1000
        config['water_pool']['t1'] = config['water_pool']['t1'].tolist()  # vary t1
        config['water_pool']['t2'] = np.arange(10, 150, 10) / 1000
        config['water_pool']['t2'] = config['water_pool']['t2'].tolist()  # vary t2
        config['water_pool']['f'] = 1

        # MT_pool
        config['mt_pool'] = {}
        config['mt_pool']['t1'] = [1950 / 1000]  # seconds
        config['mt_pool']['t2'] = [10e-6]  # seconds
        config['mt_pool']['k'] = np.arange(5, 115, 5).tolist()
        config['mt_pool']['dw'] = -2
        config['mt_pool']['f'] = (np.arange(2e3, 30e3 + 2e3, 2e3) / 111e3).tolist()
        config['mt_pool']['lineshape'] = 'SuperLorentzian'

        # Magnetization parameters
        config['scale'] = 1
        config['reset_init_mag'] = 0

        # Scanner info
        config['b0'] = 3.0  # Tesla
        config['gamma'] = 267.5153  # rad / μT
        config['freq'] = config['b0'] * config['gamma']  / (2 * np.pi)  # MHz
        config['b0_inhom'] = 0
        config['rel_b1'] = 1

        # Additional info
        config['verbose'] = 0
        config['max_pulse_samples'] = 100
        config['num_workers'] = 12
        config['shuffle'] = True  

        self.cfg = config


class ConfigPhantom(Config):
    def __init__(self):
        config = {}
        config['yaml_fn'] = 'scenario_3T.yaml'
        config['seq_fn'] = 'acq_protocol_3T.seq'
        config['dict_fn'] = 'dict_3T.mat'

        # Water_pool
        # config['water_pool'] = {}
        # config['water_pool']['t1'] = np.arange(2500, 3300, 100) / 1000
        # config['water_pool']['t1'] = config['water_pool']['t1'].tolist()  # vary t1
        # config['water_pool']['t2'] = np.arange(600, 1250, 50) / 1000
        # config['water_pool']['t2'] = config['water_pool']['t2'].tolist()  # vary t2
        # config['water_pool']['f'] = 1
        config['water_pool'] = {}
        config['water_pool']['t1'] = np.arange(2500, 3300, 100) / 1000
        config['water_pool']['t1'] = config['water_pool']['t1'].tolist()  # vary t1
        config['water_pool']['t2'] = np.arange(600, 1050, 50) / 1000
        config['water_pool']['t2'] = config['water_pool']['t2'].tolist()  # vary t2
        config['water_pool']['f'] = 1

        # Solute pool
        config['cest_pool'] = {}
        config['cest_pool']['Amine'] = {}
        config['cest_pool']['Amine']['t1'] = [2800 / 1000]
        config['cest_pool']['Amine']['t2'] = [40 / 1000]
        config['cest_pool']['Amine']['k'] = np.arange(100, 1410, 10).tolist()
        config['cest_pool']['Amine']['dw'] = 3
        config['cest_pool']['Amine']['f'] = np.arange(10, 120, 5) * 3 / 111000
        config['cest_pool']['Amine']['f'] = config['cest_pool']['Amine']['f'].tolist()

        # Fill initial magnetization info
        config['scale'] = 1
        config['reset_init_mag'] = 0

        # Fill scanner info
        config['b0'] = 3.0
        config['gamma'] = 267.5153
        config['freq'] = config['b0'] * config['gamma']  / (2 * np.pi)  # MHz
        config['b0_inhom'] = 0
        config['rel_b1'] = 1

        # Fill additional info
        config['verbose'] = 0
        config['max_pulse_samples'] = 100
        config['num_workers'] = 12
        config['shuffle'] = True  

        self.cfg = config


class ConfigPhantom7T(Config):
    def __init__(self):
        config = {}
        config['yaml_fn'] = 'scenario_3T.yaml'
        config['seq_fn'] = 'acq_protocol_3T.seq'
        config['dict_fn'] = 'dict_3T.mat'

        # Water_pool
        # config['water_pool'] = {}
        # config['water_pool']['t1'] = np.arange(2500, 3300, 100) / 1000
        # config['water_pool']['t1'] = config['water_pool']['t1'].tolist()  # vary t1
        # config['water_pool']['t2'] = np.arange(600, 1250, 50) / 1000
        # config['water_pool']['t2'] = config['water_pool']['t2'].tolist()  # vary t2
        # config['water_pool']['f'] = 1
        config['water_pool'] = {}
        config['water_pool']['t1'] = np.arange(2500, 3300, 100) / 1000
        config['water_pool']['t1'] = config['water_pool']['t1'].tolist()  # vary t1
        config['water_pool']['t2'] = np.arange(600, 1250, 50) / 1000
        config['water_pool']['t2'] = config['water_pool']['t2'].tolist()  # vary t2
        config['water_pool']['f'] = 1

        # Solute pool
        config['cest_pool'] = {}
        config['cest_pool']['Amine'] = {}
        config['cest_pool']['Amine']['t1'] = [2800 / 1000]
        config['cest_pool']['Amine']['t2'] = [40 / 1000]
        config['cest_pool']['Amine']['k'] = np.arange(100, 1410, 10).tolist()
        config['cest_pool']['Amine']['dw'] = 3
        config['cest_pool']['Amine']['f'] = np.arange(10, 120, 5) * 3 / 111000
        config['cest_pool']['Amine']['f'] = config['cest_pool']['Amine']['f'].tolist()

        # Fill initial magnetization info
        config['scale'] = 1
        config['reset_init_mag'] = 0

        # Fill scanner info
        config['b0'] = 7.0
        config['gamma'] = 267.5153
        config['freq'] = config['b0'] * config['gamma']  / (2 * np.pi)  # MHz
        config['b0_inhom'] = 0
        config['rel_b1'] = 1

        # Fill additional info
        config['verbose'] = 0
        config['max_pulse_samples'] = 100
        config['num_workers'] = 12
        config['shuffle'] = True  

        self.cfg = config


class ConfigPreclinical(Config):
    def __init__(self):
        config = {}
        config['yaml_fn'] = 'scenario3T.yaml'
        config['seq_fn'] = 'acq_protocol3T.seq'
        config['dict_fn'] = 'dict3T.mat'

        # Water_pool
        config['water_pool'] = {}
        config['water_pool']['t1'] = np.arange(2500, 3350, 50) / 1000
        config['water_pool']['t1'] = config['water_pool']['t1'].tolist()  # vary t1
        config['water_pool']['t2'] = np.arange(600, 1250, 50) / 1000
        config['water_pool']['t2'] = config['water_pool']['t2'].tolist()  # vary t2
        config['water_pool']['f'] = 1

        # Solute pool
        config['cest_pool'] = {}
        config['cest_pool']['Amine'] = {}
        config['cest_pool']['Amine']['t1'] = [2800 / 1000]
        config['cest_pool']['Amine']['t2'] = [40 / 1000]
        config['cest_pool']['Amine']['k'] = np.arange(100, 1410, 10).tolist()
        config['cest_pool']['Amine']['dw'] = 3
        config['cest_pool']['Amine']['f'] = np.arange(10, 125, 5) * 3 / 111000
        config['cest_pool']['Amine']['f'] = config['cest_pool']['Amine']['f'].tolist()

        # Fill initial magnetization info
        config['scale'] = 1
        config['reset_init_mag'] = 0

        # Fill scanner info
        config['b0'] = 7.0
        config['gamma'] = 267.5153
        config['b0_inhom'] = 0
        config['rel_b1'] = 1

        # Fill additional info
        config['verbose'] = 0
        config['max_pulse_samples'] = 100
        config['num_workers'] = 18

        self.cfg = config


class ConfigClinical(Config):
    def __init__(self):
        config = {}
        config['yaml_fn'] = 'scenario3T.yaml'
        config['seq_fn'] = 'acq_protocol3T.seq'
        config['dict_fn'] = 'dict3T.mat'

        # Water_pool
        config['water_pool'] = {}
        config['water_pool']['t1'] = np.arange(2500, 3300, 100) / 1000
        config['water_pool']['t1'] = config['water_pool']['t1'].tolist()  # vary t1
        config['water_pool']['t2'] = np.arange(600, 1250, 50) / 1000
        config['water_pool']['t2'] = config['water_pool']['t2'].tolist()  # vary t2
        config['water_pool']['f'] = 1

        # Solute pool
        config['cest_pool'] = {}
        config['cest_pool']['Amine'] = {}
        config['cest_pool']['Amine']['t1'] = [2800 / 1000]
        config['cest_pool']['Amine']['t2'] = [40 / 1000]
        config['cest_pool']['Amine']['k'] = np.arange(100, 1410, 10).tolist()
        config['cest_pool']['Amine']['dw'] = 3
        config['cest_pool']['Amine']['f'] = np.arange(10, 120, 5) * 3 / 111000
        config['cest_pool']['Amine']['f'] = config['cest_pool']['Amine']['f'].tolist()


        # Fill initial magnetization info
        config['scale'] = 1
        config['reset_init_mag'] = 0

        # Fill scanner info
        config['b0'] = 3.0
        config['gamma'] = 267.5153
        config['freq'] = 127.7153
        config['b0_inhom'] = 0
        config['rel_b1'] = 1

        # Fill additional info
        config['verbose'] = 0
        config['max_pulse_samples'] = 100
        config['num_workers'] = 18

        self.cfg = config