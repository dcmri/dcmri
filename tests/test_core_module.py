import numpy as np
import dcmri as dc


# default_data = {
#     'x': 1.0, 'x_1': 1.0,
#     'gain': 2.0, 'c': 3, 'ymax': 5.0,
#     'gain_1': 2.0, 'c_1': 3, 'ymax_1': 5.0,
#     'gain_2': 4.0, 'c_2': 1, 'ymax_2': 10.0,
# }


class Gain(dc.Module):
    _options = {
        'offset': {True, False},
        'kind': {'linear', 'saturating'},
        'mode': {'plain', 'with_peak'},
    }
    _default_state = {
        'offset': False, 
        'kind': 'linear', 
        'mode': 'with_peak'
    }
    def _run(self, p):
        y = p['gain'] * p['x']
        if self._state['offset']:
            y += p['c']
        if self._state['kind'] == 'saturating':
            y = np.minimum(y, p['ymax'])
        return {'y': y, 'peak': np.max(y)}

    def _inputs(self):
        inputs = {'x', 'gain'}
        if self._state['offset']:
            inputs |= {'c'}
        if self._state['kind'] == 'saturating':
            inputs |= {'ymax'}
        return inputs

    def _outputs(self):
        outputs = {'y'}
        if self._state['mode'] == 'with_peak':
            outputs |= {'peak'}
        return outputs

    def _data(self):
        return {'x': 1.0, 'gain': 2.0, 'c': 3, 'ymax':5.0}



class Chain(dc.Module):
    _options = {
        'kind': Gain._options['kind'],
        'mode': Gain._options['mode'],
        'offset_1': Gain._options['offset'],
        'offset_2': Gain._options['offset'],
    }
    _default_state = {
        'kind': Gain._default_state['kind'],
        'mode': Gain._default_state['mode'],
        'offset_1': Gain._default_state['offset'],
        'offset_2': Gain._default_state['offset'],
    }
    def _init(self):
        self._first = Gain().map(
            imap = {'gain':'gain_1', 'c':'c_1', 'ymax':'ymax_1'},
            omap = {'y':'y_1'},
            smap = {'offset':'offset_1', 'mode': 'fixed'},
        ).set({'fixed':'plain'})

        self._second = Gain().map(
            imap = {'x':'y_1', 'gain':'gain_2', 'c':'c_2', 'ymax':'ymax_2'},
            smap = {'offset': 'offset_2'},
        )
    def _set(self, state):
        self._first.set(state)
        self._second.set(state)

    def _inputs(self):
        inputs = self._first.inputs | self._second.inputs
        inputs -= self._first.outputs
        return inputs

    def _outputs(self):
        return self._second.outputs

    def _run(self, data):
        data |= self._first.run(data)
        data |= self._second.run(data)
        return data

    def _data(self):
        return self._first.data() | self._second.data()


class Add(dc.Module):
    _options = {'mode': Gain._options['mode']}
    _default_state = {'mode': Gain._default_state['mode']}

    def _inputs(self):
        return {'x_1', 'x_2'}

    def _outputs(self):
        return {'y'} if self._state['mode']=='plain' else {'y', 'peak'}

    def _run(self, data):
        y = data['x_1'] + data['x_2']
        return {'y': y, 'peak': np.max(y)}


class ChainGain(dc.Module):
    _options = {
        'mode': Gain._options['mode'],
        'kind_1': Gain._options['kind'],
        'kind_2': Gain._options['kind'],
        'offset_1': Gain._options['offset'],
        'offset_2': Gain._options['offset'],
    }
    _default_state = {
        'mode': Gain._default_state['mode'],
        'kind_1': Gain._default_state['kind'],
        'kind_2': Gain._default_state['kind'],
        'offset_1': Gain._default_state['offset'],
        'offset_2': Gain._default_state['offset'],
    }
    def _init(self):
        self._gain = Gain().map(
            imap = {'gain':'gain_2', 'c':'c_2', 'ymax':'ymax_2'},
            omap = {'y':'y_2'},
            smap = {'offset':'offset_2', 'kind': 'kind_2', 'mode': 'fixed'},
        ).set({'fixed':'plain'})

        self._chain = Chain().map(
            imap = {'gain_2':'gain_1', 'c_2':'c_1', 'ymax_2':'ymax_1'},
            omap = {'y':'y_1'},
            smap = {'kind': 'kind_1', 'mode': 'fixed'},
        ).set({'fixed':'plain'})

        self._add = Add().map(
            imap = {'x_1': 'y_1', 'x_2': 'y_2'}
        )
    def _set(self, state):
        self._gain.set(state)
        self._chain.set(state)
        self._add.set(state)

    def _inputs(self):
        return self._gain.inputs | self._chain.inputs

    def _outputs(self):
        return self._add.outputs

    def _run(self, data):
        data = self._gain.run(data) | self._chain.run(data)
        return self._add.run(data)

    def _data(self):
        return self._gain.data() | self._chain.data()


class Toggle(dc.Module):
    _options = ChainGain._options | {'parallel': {True, False}}
    _default_state = ChainGain._default_state | {'parallel': True}

    def _init(self):
        self._first = ChainGain().map(omap={'y': 'y_1'})
        self._second = ChainGain()
        self._add = Add().map(imap={'x_1':'y_1', 'x_2':'y_2'})

    def _set(self, state):
        if state['parallel']:
            self._second.map(imap={'x': 'x'}, omap={'y': 'y_2'})
        else:
            self._second.map(imap={'x': 'y_1'}, omap={'y': 'y'})
        self._first.set(state)
        self._second.set(state)
        self._add.set(state)

    def _inputs(self):
        return self._first.inputs

    def _outputs(self):
        if self._state['parallel']:
            return self._add.outputs
        else:
            return self._second.outputs

    def _run(self, data):
        data |= self._first.run(data)
        data |= self._second.run(data)
        if self._state['parallel']:
            return self._add.run(data)
        else:
            return data

class Toggle(dc.Module):
    _options = ChainGain._options | {'parallel': {True, False}}
    _default_state = ChainGain._default_state | {'parallel': True}

    def _init(self):
        self._first = ChainGain().map(omap={'y': 'y_1'})
        self._second = ChainGain()
        self._add = Add().map(imap={'x_1':'y_1', 'x_2':'y_2'})

    def _set(self, state):
        if state['parallel']:
            self._second.map(imap={'x': 'x'}, omap={'y': 'y_2'})
        else:
            self._second.map(imap={'x': 'y_1'}, omap={'y': 'y'})
        self._first.set(state)
        self._second.set(state)
        self._add.set(state)

    def _inputs(self):
        return self._first.inputs

    def _outputs(self):
        if self._state['parallel']:
            return self._add.outputs
        else:
            return self._second.outputs

    def _run(self, data):
        data |= self._first.run(data)
        data |= self._second.run(data)
        if self._state['parallel']:
            return self._add.run(data)
        else:
            return data

    def _data(self):
        return self._first._data() | self._second._data()
        


def test_docs():

    # Data for testing - defaults except for inputs
    x = np.array([1.0, 2.0, 3.0])
    data = {'x': x, 'x_1': x}

    model = Gain()
    assert 'offset' in model.settings
    assert 'c' not in model.inputs

    model.map(
        smap = {'offset': 'offset_1', 'mode': 'mode_1'}, 
        imap = {'x': 'x_1', 'gain': 'gain_1'},
        omap = {'peak': 'peak_1'}
    )
    assert 'offset' not in model.settings
    assert 'offset' not in model.state
    assert 'c' not in model.inputs
    assert model.state['offset_1'] == False
    
    # This does not do anything (invalid key sliently dropped)
    model.set({'offset': True})
    assert model.state['offset_1'] == False
    model.set({'offset_1': True})
    assert model.state['offset_1'] == True

    model.set({'offset_1': True, 'kind': 'saturating'})
    model.run(data)

    model = Chain().set({'offset_1': True, 'offset_2': True})
    assert {'c_1', 'c_2'} < model.inputs
    model.run(data)

    ChainGain().set({
        'offset_1': True, 
        'offset_2': True, 
        'kind_1': 'saturating', 
    }).run(data)

    model = Toggle()
    result_parallel = model.run(data)
    model.set({'parallel': False})
    result_serial = model.run(data)

    assert result_serial['peak'] > result_parallel['peak']

    i, o = Toggle.all_io()

    # Parallel and sequential
    Toggle().run(data)
    Toggle().set({'parallel': False}).run(data)


if __name__ == '__main__':
    test_docs()

    print("==================================================")
    print(f"All Module tests passing!")
    print("==================================================")