import time
import matplotlib.pyplot as plt
from tqdm import tqdm

from dcmri import Kidney
from dcmri.core.module import InvalidState


def test_kidney(cls=Kidney):
    def _test_config(cnfg):
        # if cnfg['sequence'] != '3D-SPGR-SS':
        #     return
        try:
            instance = cls(**cnfg)
        except InvalidState:
            return

        # print(cnfg)
        data = instance._dummy_data()
        instance(data)
        
        # print(f"  [Total model execution time: {elapsed:.4f}s]")

    cls.print_configs()
    cls.print_all_io(verbose=1, simple=False, sample=1e3, seed=51)

    configs = cls.all_configs(sample=1e3, seed=51)
    for cnfg in tqdm(configs, desc=f'Testing {cls.__name__}'):
        _test_config(cnfg)

    print(f'Successfully covered {len(configs)} {cls.__name__} configurations!')


def test_kidney_instance():
    # model = Kidney()
    # print(model.config)
    # return
    cnfg = {'t1_relaxation': 'lin', 't2_relaxation': None, 't2s_relaxation': None, 'inflow': 'none', 'sequence': 'ZTE-3D-IR-SPGR-SS', 'magnitude': False, 'trigger': False, 'calibrate': False, 'compartments': ('bc', 'u'), 'baseline': 'literature', 'kinetics': '2PF'}
    try:
        model = Kidney(**cnfg)
    except InvalidState as e:
        print(e)
        return
    model.print_inputs()
    model.print_outputs()

    data = model._dummy_data()
    results = model(data)

    plt.plot(results['tS_ki'], results['S_ki'][0, 0, :], 'ro')
    # plt.plot(results['tC'], results['C'][0], 'ro')

    plt.show()

if __name__ == '__main__':
    # test_kidney_instance()
    test_kidney()
    
    print('All Kidney coverage tests passed!!')