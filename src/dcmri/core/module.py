from copy import deepcopy
import textwrap
import math
import itertools

from tqdm import tqdm
import numpy as np


class InvalidState(Exception):
    """Exception raised when module or model is created with an invalid state."""
    pass


class Module:
    """Abstract base class for configurable and modular model functions

    See :ref:`modules-guide` for more detail on modules, what they are for
    and how to use them.

    Example
    -------
    Define a module that adds two numbers:

    .. jupyter-execute::

        import dcmri as dc

        class Add(dc.Module):
            def _inputs(self):
                return {'x_1', 'x_2'}
            def _outputs(self):
                return {'y'}
            def _run(self, data):
                return {'y': data['x_1'] + data['x_2']}

    Run the module on data:

    .. jupyter-execute::

        data = {'x_1': 1, 'x_2': 2}
        Add().run(data)
    """

    #: Required: dictionary of valid state options.
    _options = {}

    #: Required: Dictionary with default state.
    _default_state = {}

    def __init__(self):
        # Maps and states are not available to use in init
        self._init()

        # Set default internal state
        # Key mappings are not available to be used in _set(state)
        state = deepcopy(self._default_state)
        self._set(state)
        self._state = state

        # Set default key mappings (identity)
        self._imap = {}
        self._omap = {}
        self._smap = {}

    def _init(self):
        """Optional can be reimplemented by a subclass"""
        pass

    @property
    def state(self):
        """Get the state as seen from outside the module.

        Returns:
            dict: External state names and values.
        """
        ext_state = {}
        for internal_key, value in self._state.items():
            if internal_key in self._smap:
                external_key = self._smap[internal_key]
            else:
                external_key = internal_key
            ext_state[external_key] = value
        return ext_state

    # Small utility for consistency with handling of inputs and outputs, not used outside the class
    def _settings(self):
        return set(self._options.keys())

    @property
    def options(self):
        """Get the state options as seen from outside the module"""
        options = {}
        for internal_key in self._settings():
            if internal_key in self._smap:
                external_key = self._smap[internal_key]
            else:
                external_key = internal_key
            options[external_key] = self._options[internal_key]
        return options

    @property
    def default_state(self):
        """Get the state options as seen from outside the module"""
        default_state = {}
        for internal_key in self._settings():
            if internal_key in self._smap:
                external_key = self._smap[internal_key]
            else:
                external_key = internal_key
            default_state[external_key] = self._default_state[internal_key]
        return default_state

    @property
    def settings(self):
        """Get the settings as seen from outside the module.

        Returns:
            set: external settings.
        """
        settings = set()
        for internal_key in self._settings():
            if internal_key in self._smap:
                external_key = self._smap[internal_key]
            else:
                external_key = internal_key
            settings.add(external_key)
        return settings

    @property
    def inputs(self):
        """Get the inputs of the current state as seen from outside the module.

        Returns:
            set: external inputs.
        """
        inputs = set()
        for internal_key in self._inputs():
            if internal_key in self._imap:
                external_key = self._imap[internal_key]
            else:
                external_key = internal_key
            inputs.add(external_key)
        return inputs

    @property
    def outputs(self):
        """Get the outputs of the current state as seen from outside the module.

        Returns:
            set: external outputs.
        """
        outputs = set()
        for internal_key in self._outputs():
            if internal_key in self._omap:
                external_key = self._omap[internal_key]
            else:
                external_key = internal_key
            outputs.add(external_key)
        return outputs


    def map(self, imap:dict=None, omap:dict=None, smap:dict=None):
        """Map internal to external names for settings, inputs and outputs."""

        # Note: maps can contain variables not in the current state (eg. all inputs)
        # so keeping entire dictionary. The filtering is done when the map is called upon.
        if imap is not None:
            self._imap = deepcopy(imap)
        if omap is not None:
            self._omap = deepcopy(omap)
        if smap is not None:
            self._smap = deepcopy(smap)
        return self

    def remap(self):
        self._imap = {}
        self._omap = {}
        self._smap = {}
        return self

    def reset(self):
        self.remap().set(deepcopy(self.default_state))
        return self

    def set(self, state: dict=None, *args, **kwargs):
        state = self._map_state(state) # Map to internal keys

        # Copy the current state
        new_state = deepcopy(self._state) 
        # Update the state with new values
        for key, value in state.items():  
            if value not in self._options[key]:
                raise InvalidState(f'{value} is not a valid value for {key} in {self.__class__.__name__}. Possible values are {self._options[key]}.')  
            new_state[key] = value

        mod_state = self._set(new_state, *args, **kwargs)
        self._state = mod_state if mod_state is not None else new_state
        return self

    def _set(self, state: dict=None, *args, **kwargs):  
        """User-defined function, only needed for dynamic configurations"""  
        pass

    def run(self, data: dict=None, *args, **kwargs) -> dict:
        """Run the module.

        The external data are translated to internal input names, missing
        inputs are filled with their default values, ``_run`` is
        executed, and the results are translated back to external names.

        Args:
            data (dict, optional): Input data, keyed by external name.
            **kwargs: Passed on to ``_run``.

        Returns:
            dict: The outputs, keyed by external name.

        Raises:
            ValueError: If an input is missing from ``data`` and has no
                default value.
        """
        p = self.data() 
        if data is not None: 
            p |= data
        p = self._map_data(p)  
        p = self._run(p, *args, **kwargs)
        return self._map_results(p)

    def _run(self, data: dict=None, *args, **kwargs) -> set: 
        """Compute the outputs from the inputs.

        Must be implemented by subclasses.

        Args:
            *args: Receives a dictionary of input values keyed by
                internal name, plus any extra arguments.

        Returns:
            dict: Output values keyed by internal name.
        """
        raise NotImplementedError('No _run method defined')

    def _map_state(self, state: dict=None):
        """Map state from external to internal. Invalid external keys are silently ignored."""
        mapped_state = {}
        for internal_key in self._settings(): 
            if internal_key in self._smap:
                external_key = self._smap[internal_key]
            else:
                external_key = internal_key
            if external_key in state:
                 mapped_state[internal_key] = state[external_key]
        return mapped_state

    def _map_inputs(self, data: dict | None) -> dict:
        if data is None:
            return None
        mapped_data = {}
        for internal_key, value in data.items():
            if internal_key in self._imap:
                external_key = self._imap[internal_key]
            else:
                external_key = internal_key
            mapped_data[external_key] = value
        return mapped_data
    
    def _map_data(self, data: dict | None, to='internal', all=True) -> dict:
        """Translate external data to a dictionary with internal input names.

        Args:
            data (dict or None): Data keyed by external name.

        Returns:
            dict: Input values keyed by internal name.

        Raises:
            ValueError: If an input is missing from ``data`` and has no
                default value.
        """
        if data is None:
            return None
        mapped_data = {}
        for internal_key in self._inputs():
            # Get external key
            if internal_key in self._imap:
                external_key = self._imap[internal_key]
            else:
                external_key = internal_key

            if to=='internal':
                # Map from external to internal
                if external_key in data:
                    mapped_data[internal_key] = data[external_key]
                elif all:
                    raise ValueError(f'Missing input {external_key} in Module {self.__class__.__name__}')
            else:
                # Map from internal to external
                if internal_key in data:
                    mapped_data[external_key] = data[internal_key]
                # else:
                #     raise ValueError(f'Missing input {internal_key} in data of Module {self.__class__.__name__}')

        return mapped_data


    def _map_results(self, results: dict | None, to='external', all=True) -> dict:
        """Translate internal results to a dictionary with external output names.

        Args:
            results (dict): Results keyed by internal output name, as
                returned by ``_run``.

        Returns:
            dict: The outputs of this module keyed by external name.
            Outputs that are missing from ``data`` are left out.
        """
        if results is None:
            return None
        mapped_results = {}
        for internal_key in self._outputs():
            if internal_key in self._omap:
                external_key = self._omap[internal_key]
            else:
                external_key = internal_key
            # Map from internal to external
            if to=='external':
                if internal_key in results:
                    mapped_results[external_key] = results[internal_key]
                elif all:
                    raise ValueError(f'Output {internal_key} not returned by {self.__class__.__name__}._run().')
            # Map from external to internal
            else:
                if external_key in results:
                    mapped_results[internal_key] = results[external_key]
                # else:
                #     raise ValueError(f'Required output {external_key} not in results of Module {self.__class__.__name__}.')

        return dict(sorted(mapped_results.items()))

    def data(self):
        data = self._data()
        return self._map_data(data, to='external')

    def _data(self):
        return {}

    def dummy_data(self, *args, **kwargs):
        data = self._dummy_data(*args, **kwargs)
        return self._map_data(data, to='external')

    def _dummy_data(self, *args, **kwargs):
        return self._data()

    def plot(self, data: dict=None, results: dict=None, **kwargs):
        if results is None and data is None:
            raise ValueError("Cannot plot without data or results")
        data = self.data() if data is None else self.data() | data
        data = self._map_data(data, to='internal')
        results = self._map_results(results, to='internal')
        if results is None:
            results = self._run(data)
        self._plot(data=data, results=results, **kwargs)

    def _plot(self, data: dict=None, results: dict=None, **kwargs):
        """Optional plotting function"""
        return


    def _inputs(self) -> set: 
        """Get the names of the inputs for the current state.

        Must be implemented by subclasses.

        Returns:
            set: Internal input names.
        """
        raise NotImplementedError('No inputs method defined')
    
    def _outputs(self) -> set: 
        """Get the names of the outputs for the current state.

        Must be implemented by subclasses.

        Returns:
            set: Internal output names.
        """
        raise NotImplementedError('No outputs method defined')



    @classmethod
    def print_options(cls):
        """Print the state options with their defaults."""
        title = f"{cls.__name__} - all states (n = {len(cls._options)})"
        print_states(title, cls._options, cls._default_state)


    @classmethod
    def all_states(cls, sample: int = None, seed: int = None, valid=False):
        """List the possible configurations of this class.

        Without ``sample``, this is the full product of all values in
        ``configs``, which can be very large. With ``sample``, random
        configurations are drawn without enumerating the product.

        Args:
            sample (int, optional): Number of random configurations to
                return. If None, all are returned.
            seed (int, optional): Seed for the random sampling.
            valid (bool, optional): If True, only return configurations
                that the class accepts, i.e. that do not raise
                ``InvalidState``. This requires instantiating each one.
                Defaults to False.

        Returns:
            list: Configurations as dictionaries of key-value pairs. With
            ``sample``, fewer are returned if the search space is
            exhausted first.
        """
        keys = list(cls._options.keys())
        value_lists = [list(cls._options[key]) for key in keys]  # sets -> lists, indexable

        def is_valid(instance:Module, cnfg):
            try:
                instance.set(cnfg)
            except InvalidState:
                return False
            return True

        if sample is None:
            # Full enumeration is unavoidable here - we need every (valid) config.
            # Build lazily so we don't hold an unfiltered copy in memory before filtering.
            total = math.prod(len(v) for v in value_lists)
            combos = itertools.product(*value_lists)
            if valid:
                combos = tqdm(combos, total=total, desc='Checking configurations..')
                result = []
                instance = cls()
                for c in combos:
                    cnfg = dict(zip(keys, c))
                    if is_valid(instance, cnfg):
                        result.append(cnfg)
                return result
            return [dict(zip(keys, c)) for c in combos]

        # Sample requested: draw random combinations directly, never touching the full product.
        rng = np.random.default_rng(seed=seed)

        seen = set()
        results = []
        pbar = tqdm(total=sample, desc='Sampling configurations..') if valid else None

        total = math.prod(len(vals) for vals in value_lists)
        if valid:
            instance = cls()

        while len(results) < sample and len(seen) < total:
            combination = tuple(vals[rng.integers(len(vals))] for vals in value_lists)
            if combination in seen:
                continue  # avoid duplicate configs, same as original replace=False
            seen.add(combination)

            cnfg = dict(zip(keys, combination))
            if valid:
                if not is_valid(instance, cnfg):
                    continue

            results.append(cnfg)
            if pbar:
                pbar.update(1)

        if pbar:
            pbar.close()

        return results

    @classmethod
    def all_io(cls, verbose=0, sample: int = None, seed: int = None):
        """Get every input and output that occurs in any valid configuration.

        Args:
            verbose (int, optional): If non-zero, show a progress bar and
                report the number of valid configurations found.
            sample (int, optional): Only inspect this many randomly drawn
                configurations (valid or not) instead of all of them.
                The result may then be incomplete.
            seed (int, optional): Seed for the random sampling.

        Returns:
            tuple: A tuple (inputs, outputs) of sets.
        """
        keys = list(cls._options.keys())
        value_lists = [list(cls._options[key]) for key in keys]

        inputs = set()
        outputs = set()
        model = cls()

        if sample is None:
            total = math.prod(len(v) for v in value_lists)

            combos = itertools.product(*value_lists)
            if verbose:
                combos = tqdm(combos, total=total, desc='Collecting in- and outputs..')

            cnt = 0
            for combination in combos:
                state = dict(zip(keys, combination))
                try:
                    model.set(state)
                except InvalidState:
                    continue
                else:
                    cnt += 1
                    inputs |= model.inputs
                    outputs |= model.outputs

            if verbose:
                print(f'{cnt} configurations found!')

            return inputs, outputs

        # Sample requested: draw random combinations directly, never touching the full product.
        rng = np.random.default_rng(seed=seed)
        total = math.prod(len(v) for v in value_lists)

        seen = set()
        results = []
        pbar = tqdm(total=sample, desc='Sampling configurations..') if verbose else None

        cnt = 0
        while len(results) < sample:
            if len(seen) >= total:
                if verbose:
                    print(f'Exhausted search space after {len(results)} combinations '
                          f'({cnt} valid) - fewer than requested sample={sample}.')
                break

            combination = tuple(vals[rng.integers(len(vals))] for vals in value_lists)
            if combination in seen:
                continue  # avoid duplicate configs, same as original replace=False
            seen.add(combination)

            state = dict(zip(keys, combination))
            results.append(state)
            if pbar:
                pbar.update(1)

            try:
                model.set(state)
            except InvalidState:
                continue
            else:
                cnt += 1
                inputs |= model.inputs
                outputs |= model.outputs

        if verbose:
            print(f'{cnt} configurations found!')

        if pbar:
            pbar.close()

        return inputs, outputs





def print_states(title, states, defaults, width=100):

    def format_values(v):
        return ", ".join(str(x) for x in sorted(v, key=str))

    key_w = max((len(str(k)) for k in states), default=3)
    key_w = max(key_w, len("Key"))

    default_w = max((len(str(defaults[k])) for k in states), default=7)
    default_w = max(default_w, len("Default"))

    if width is not None:
        # fixed total width -> derive value column width from it
        table_width = width
        val_w = table_width - key_w - default_w - 10
        val_w = max(val_w, len("Values"), 10)  # keep a sane minimum
        table_width = key_w + val_w + default_w + 10  # recompute in case val_w was clamped
    else:
        # auto width, as before
        val_w = max((len(format_values(v)) for v in states.values()), default=6)
        val_w = max(val_w, len("Values"))
        table_width = key_w + val_w + default_w + 10

    def row(key, values, default):
        return f"| {key:<{key_w}} | {values:<{val_w}} | {default:<{default_w}} |"

    def spanning_row(text):
        inner_width = table_width - 4  # account for "| " and " |"
        return f"| {text.center(inner_width)} |"

    divider = "+" + "-" * (key_w + 2) + "+" + "-" * (val_w + 2) + "+" + "-" * (default_w + 2) + "+"
    outer_border = "+" + "-" * (table_width - 2) + "+"

    lines = [outer_border]
    lines.append(spanning_row(title))
    lines.append(divider)
    lines.append(row("Key", "Values", "Default"))
    lines.append(divider)

    for k, v in states.items():
        text = format_values(v)
        wrapped = textwrap.wrap(text, width=val_w, break_long_words=False, break_on_hyphens=False)
        wrapped = wrapped or [""]  # keep empty-set rows visible

        lines.append(row(str(k), wrapped[0], str(defaults[k])))
        for cont in wrapped[1:]:
            lines.append(row("", cont, ""))  # continuation rows: blank key/default columns

    lines.append(outer_border)
    lines.append("")

    print("\n".join(lines))
