from joblib import Parallel, delayed

import numpy as np
from tqdm import tqdm

import dcmri as dc

SEED = 52
INPUT_SAMPLE = 1e4
STATES_SAMPLE = 1e4

TISSUE = [
    dc.KineticsTissueX,
    dc.KineticsLiver,
    dc.KineticsKidney,
    dc.KineticsKidneys,
    dc.KineticsCortMed,
    dc.RelaxivityGeneric,
    dc.RelaxivityArtery,
    dc.RelaxivityKidney,
    dc.RelaxivityLiver,
    dc.RelaxivityTissueX,
    dc.WaterExchangeGeneric,
    dc.WaterExchangeArtery,
    dc.WaterExchangeKidney,
    dc.WaterExchangeLiver,
    dc.WaterExchangeTissueX,
]
KINETICS = [
    dc.Flux,
    dc.FluxInjection,
    dc.FluxTissueX,
    dc.FluxAorta,
    dc.Conc,
    dc.ConcAorta,
    dc.ConcLiver,
    dc.ConcAortaLiver,
    dc.ConcAortaPortalLiver,
    dc.ConcKidney,
    dc.ConcAortaKidneys,
    dc.ConcCortMed,
    dc.ConcTissueX,
    dc.ConcTissueLS,
]
RELAX = [
    dc.R1,
    dc.R2,
    dc.R2s,
    dc.Relax,
    dc.ConcToRelax,
]
BLOCH = [
    dc.MzInflowPrep, 
    dc.MzPrep,
    dc.MxyReadMz,
    dc.Magnetization,
]
SIGNAL = [
    dc.SignalToConc,
    dc.Signal,
    dc.RelaxToSignal,
    dc.ConcToSignal,
]
FORWARD = [
    dc.CortMed, 
    dc.TissueLS,
    dc.TissueX,
    dc.Kidney,
    dc.Liver,
    dc.AortaLiverSplitDrug,
    dc.AortaLiverSplit,
    dc.AortaPortalLiver,
    dc.AortaLiver,
    dc.AortaKidneys,
    dc.Aorta,
]
INVERSE = [
    dc.TissueLS,
    dc.TissueX,
    dc.CortMed, 
    dc.Kidney,
    dc.Liver,
    dc.AortaLiverSplitDrug,
    dc.AortaLiverSplit,
    dc.AortaLiverDrug,
    dc.InverseAorta,
    dc.InverseAortaLiver,
    dc.InverseAortaPortalLiver,
    dc.InverseAortaKidneys,
]
DRO = [
    dc.Parker,
]

def _test_class(cls: type[dc.Module]):
    #cls.all_io(seed=SEED, sample=INPUT_SAMPLE)

    def _test_state(instance: dc.Module, state):
        instance.reset()
        try:
            instance.set(state)
        except dc.InvalidState:
            return 1
        try:
            data = instance.dummy_data()
        except Exception as e:
            print(f"Error getting dummy data {cls.__name__} in state {state}: {e}")
            data = instance.dummy_data()
            raise
        try:
            instance.run(data)
        except RuntimeError as e:
            print(f"Runtime error running {cls.__name__} in state {state}: {e}")
            return 0
        except Exception as e:
            print(f"Error running {cls.__name__} in state {state}: {e}")
            raise  
        return 2

    instance = cls()
    states = cls.all_states(seed=SEED, sample=STATES_SAMPLE)

    success = Parallel(n_jobs=-1)(
        delayed(_test_state)(instance, state) 
        for state in states
    )
    # success = [_test_state(instance, state) for state in tqdm(states, desc=f'Testing {cls.__name__}')]

    success = np.array(success)
    total = len(states)
    failed = np.sum(success == 0)
    invalid = np.sum(success == 1)
    fit_found = np.sum(success == 2)
    print(f'{cls.__name__} testing {total} states: {invalid} invalid, {fit_found} successful, {failed} fit failures.')


def _test_group(group):
    for cls in group:
        _test_class(cls)


def test_coverage():
    _test_group(TISSUE)
    _test_group(KINETICS)
    _test_group(RELAX)
    _test_group(BLOCH)
    _test_group(SIGNAL)
    _test_group(FORWARD)
    _test_group(INVERSE)
    _test_group(DRO)

if __name__ == "__main__":
    test_coverage()
    
    print('All module coverage tests passing!')