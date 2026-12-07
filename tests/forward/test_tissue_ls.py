import time
import matplotlib.pyplot as plt
from tqdm import tqdm

from dcmri import TissueLS
from dcmri.core.module import InvalidState


def test_tissue_ls(cls=TissueLS):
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

    cls.print_configs()
    cls.print_all_io(verbose=1, simple=False)

    configs = cls.all_configs()
    for cnfg in tqdm(configs, desc=f'Testing {cls.__name__}'):
        _test_config(cnfg)

    print(f'Successfully covered {len(configs)} {cls.__name__} configurations!')


def test_tissue_ls_instance():
    # model = TissueLS()
    # print(model.config)
    # return
    cnfg = {'t1_relaxation': 'lin', 't2_relaxation': None, 't2s_relaxation': 'lin', 'inflow': 'none', 'sequence': '3D-SPGR-SS', 'magnitude': True, 'trigger': False, 'calibrate': False, 'baseline': 'literature'}
    try:
        model = TissueLS(**cnfg)
    except InvalidState as e:
        print(e)
        return
    model.print_inputs()
    model.print_outputs()

    data = model._dummy_data()
    results = model(data)

    plt.plot(results['tS'], results['S'][0, 0, :], 'ro')
    # plt.plot(results['tC'], results['C'][0], 'ro')

    plt.show()

if __name__ == '__main__':
    # test_tissue_ls_instance()
    test_tissue_ls()
    
    print('All TissueLS coverage tests passed!!')