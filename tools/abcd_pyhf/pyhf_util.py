import math
import multiprocessing.pool

import numpy as np

import pyhf

import json

from .pool_utils import starmap_with_kwargs

with open('config.json') as config_file:
	configs = json.load(config_file)

nplanes = configs['Number of ABCDs']

#print("Number of ABCDs:", nplanes)

signal_regions = []
control_regions = []

bkg_normalization_name = []
bkg_scale_factor_1_name = []
bkg_scale_factor_2_name = []

signal_uncertainty_name = []
bkg_uncertainty_name = []

bkg_normalization = []

def normfactor(name):
    return {'name': name, 'type': 'normfactor', 'data': None}

for i in range(nplanes):
	signal_regions.append('A'+str(i+1))
	control_regions.append('B'+str(i+1))
	control_regions.append('C'+str(i+1))
	control_regions.append('D'+str(i+1))
	bkg_normalization_name.append('NB_'+str(i+1))
	bkg_scale_factor_1_name.append('tauB_'+str(i+1))
	bkg_scale_factor_2_name.append('tauC_'+str(i+1))
	signal_uncertainty_name.append('signal_unc'+str(i+1));
	bkg_uncertainty_name.append('bkg_unc'+str(i+1));
	bkg_normalization.append(normfactor(bkg_normalization_name[i]))

all_regions = signal_regions + control_regions
#all_regions = ['A1','B1','C1','D1','A2','B2','C2','D2']
#all_regions = ['A1','A2','B1','B2','C1','C2','D1','D2']
#all_regions = ['A1','B1','C1','D1']
#print(all_regions)

poi_name = 'mu'

def create_model(signal_yield, signal_uncertainty, bkg_uncertainty, blinded):

	bkg_modifiers = {}
	signal_modifiers = {}

	for i in range(nplanes):
		bkg_modifiers[signal_regions[i]] = [
			bkg_normalization[i],
			{
				'name': bkg_uncertainty_name[i],
				'type': 'normsys',
				'data': {
					'hi': 1 + bkg_uncertainty[i],
					'lo': 1 - bkg_uncertainty[i],
				},
			},
		]
		bkg_modifiers[control_regions[i*3]] = [
			bkg_normalization[i],
			normfactor(bkg_scale_factor_1_name[i]),
		]
		bkg_modifiers[control_regions[i*3+1]] = [
			bkg_normalization[i],
			normfactor(bkg_scale_factor_2_name[i]),
		]
		bkg_modifiers[control_regions[i*3+2]] = [
			bkg_normalization[i],
			normfactor(bkg_scale_factor_1_name[i]),
			normfactor(bkg_scale_factor_2_name[i]),
		]
		
		signal_modifiers[signal_regions[i]] = [
			normfactor('mu'),
			{
				'name': signal_uncertainty_name[i],
				'type': 'normsys',
				'data': {
					'hi': 1 + signal_uncertainty[i],
					'lo': 1 - signal_uncertainty[i],
				},
			},
		]					
		signal_modifiers[control_regions[i*3]] = signal_modifiers[signal_regions[i]]
		signal_modifiers[control_regions[i*3+1]] = signal_modifiers[signal_regions[i]]
		signal_modifiers[control_regions[i*3+2]] = signal_modifiers[signal_regions[i]]

	regions_to_include = control_regions if blinded is True else all_regions

	#print(signal_modifiers)

	spec = {
		'channels': [
			{
				'name': region,
				'samples': [
					{
						'name': 'signal',
						'data': [
							signal_yield[region]
							#signal_yield[region] / 1.6
							#signal_yield[region] / signal_yield[signal_regions[0]]
						],
						'modifiers': signal_modifiers[region],
					},
					{
						'name': 'background',
						'data': [1],
						'modifiers': bkg_modifiers[region],
					},
				],
			}
			for region in regions_to_include
		]
	}
	return pyhf.Model(spec)


def get_data(observed_yields, model):
#	if signal_regions[0] not in observed_yields:
#		data = [
#			observed_yields[region] for region in control_regions
#		] + model.config.auxdata
#	else:
	data = [
		observed_yields[region] for region in model.config.channels
	] + model.config.auxdata
	#data = {key:[value] for (key,value) in observed_yields.items()}
	#data = pyhf.tensorlib.astensor([observed_yields[region] for region in all_regions] + model.config.auxdata)
	return data


def get_init_pars(observed_yields, model):
	background_normalization_estimate = {}
	bkg_scale_factor_1_estimate = {}
	bkg_scale_factor_2_estimate = {}
	init_pars = model.config.suggested_init()
	init_pars[model.config.par_order.index(poi_name)] = 0
	for i in range(nplanes):
		background_normalization_estimate[bkg_normalization_name[i]] = (
			observed_yields[control_regions[i*3]]
			* observed_yields[control_regions[i*3+1]]
			/ observed_yields[control_regions[i*3+2]]
		)
		bkg_scale_factor_1_estimate[bkg_scale_factor_1_name[i]] = (
			observed_yields[control_regions[i*3]] / background_normalization_estimate[bkg_normalization_name[i]]
		)
		bkg_scale_factor_2_estimate[bkg_scale_factor_2_name[i]] = (
			observed_yields[control_regions[i*3+1]] / background_normalization_estimate[bkg_normalization_name[i]]
		)
		init_pars[
			model.config.par_order.index(bkg_normalization_name[i])
		] = background_normalization_estimate[bkg_normalization_name[i]]
		init_pars[
			model.config.par_order.index(bkg_scale_factor_1_name[i])
		] = bkg_scale_factor_1_estimate[bkg_scale_factor_1_name[i]]
		init_pars[
			model.config.par_order.index(bkg_scale_factor_2_name[i])
		] = bkg_scale_factor_2_estimate[bkg_scale_factor_2_name[i]]		
	return init_pars


def get_par_bounds(observed_yields, model):
	background_normalization_estimate = {}
	bkg_scale_factor_1_estimate = {}
	bkg_scale_factor_2_estimate = {}
	background_normalization_max = []
	par_bounds = model.config.suggested_bounds()
	for i in range(nplanes):
		background_normalization_estimate[bkg_normalization_name[i]] = (
			observed_yields[control_regions[i*3]]
			* observed_yields[control_regions[i*3+1]]
			/ observed_yields[control_regions[i*3+2]]
		)
		bkg_scale_factor_1_estimate[bkg_scale_factor_1_name[i]] = (
			observed_yields[control_regions[i*3]] / background_normalization_estimate[bkg_normalization_name[i]]
		)
		bkg_scale_factor_2_estimate[bkg_scale_factor_2_name[i]] = (
			observed_yields[control_regions[i*3+1]] / background_normalization_estimate[bkg_normalization_name[i]]
		)

		if (
			signal_regions[i] in observed_yields
			and observed_yields[signal_regions[i]] > background_normalization_estimate[bkg_normalization_name[i]]
		):
			background_normalization_max.append(observed_yields[
				signal_regions[i]
				] + 5 * math.sqrt(observed_yields[signal_regions[i]])
			)
		else:
			background_normalization_max.append(max(
				(
					background_normalization_estimate[bkg_normalization_name[i]]
					+ 5 * math.sqrt(background_normalization_estimate[bkg_normalization_name[i]])
				),
				10,
			))
		par_bounds[model.config.par_order.index(bkg_normalization_name[i])] = (
			0,
			background_normalization_max[i],
		)
		par_bounds[model.config.par_order.index(bkg_scale_factor_1_name[i])] = (
			0,
			5 * bkg_scale_factor_1_estimate[bkg_scale_factor_1_name[i]],
		)
		par_bounds[model.config.par_order.index(bkg_scale_factor_2_name[i])] = (
			0,
			5 * bkg_scale_factor_2_estimate[bkg_scale_factor_2_name[i]],
		)
	poi_max = 1e5
	#poi_max = 20
	#poi_max = math.ceil(background_normalization_max[0])
	par_bounds[model.config.par_order.index(poi_name)] = (0, poi_max)
	return par_bounds


def get_fixed_params(model, bkg_only=False):
	fixed_params = model.config.suggested_fixed()
	if bkg_only:
		for i in range(nplanes):
			fixed_params[
				model.config.par_names.index(signal_uncertainty_name[i])
			] = True
	return fixed_params


def fixed_poi_fit(
    poi_val,
    data,
    pdf,
    init_pars,
    par_bounds,
    fixed_params,
    return_uncertainties,
):
    if return_uncertainties:
        backend, original_optimizer = pyhf.get_backend()
        pyhf.set_backend(backend, pyhf.optimize.minuit_optimizer())

    result = pyhf.infer.mle.fixed_poi_fit(
        poi_val=poi_val,
        data=data,
        pdf=pdf,
        init_pars=init_pars,
        par_bounds=par_bounds,
        fixed_params=fixed_params,
        return_uncertainties=return_uncertainties,
    )

    if return_uncertainties:
        pyhf.set_backend(backend, original_optimizer)

    return result


def fit(data, pdf, init_pars, par_bounds, fixed_params, return_uncertainties):
    #if return_uncertainties:
    #    backend, original_optimizer = pyhf.get_backend()
    #    pyhf.set_backend(backend, pyhf.optimize.minuit_optimizer())

    result = pyhf.infer.mle.fit(
        data=data,
        pdf=pdf,
        init_pars=init_pars,
        par_bounds=par_bounds,
        fixed_params=fixed_params,
        return_uncertainties=return_uncertainties,
    )

    print('fit test')
    print(result)

    #if return_uncertainties:
    #    pyhf.set_backend(backend, original_optimizer)

    return result


def fixed_poi_fit_scan(
    data, model, init_pars, par_bounds, fixed_params, poi_values=None
):
    if poi_values is None:
        poi_max = par_bounds[model.config.par_order.index(poi_name)][1]
        poi_values = np.linspace(0, poi_max, int(poi_max) + 1)
    other_args = (data, model, init_pars, par_bounds, fixed_params)
    with multiprocessing.pool.Pool() as pool:
        results = pool.starmap(
            pyhf.infer.mle.fixed_poi_fit,
            zip(poi_values, *([arg] * len(poi_values) for arg in other_args)),
        )
    return poi_values, np.array(results)


def hypotest_scan(
    data,
    model,
    init_pars,
    par_bounds,
    fixed_params,
    poi_values=None,
    calctype='asymptotics',
    return_tail_probs=False,
    return_expected=False,
    return_expected_set=False,
    **kwargs
):
    #backend, old_opt = pyhf.get_backend()
    #new_opt = pyhf.optimize.scipy_optimizer(tolerance = 0.001)
    #new_opt = pyhf.optimize.minuit_optimizer(steps=1000,tolerance=0.01)
    #new_opt = pyhf.optimize.minuit_optimizer()
    #print(new_opt)
    #pyhf.set_backend(backend, new_opt)
    if poi_values is None:
        poi_max = par_bounds[model.config.par_order.index(poi_name)][1]
        #poi_values = np.linspace(0, poi_max, int(poi_max) + 1)
        #poi_values = np.linspace(0, poi_max, 400)
        #poi_values = np.logspace(-3, 1, base = 10, num=50)
        # poi_values = np.logspace(-2, 3, base = 10, num=50)
        
        poi_values = np.logspace(-5, 5, base=10, num=200)
        
    other_args = [
        data,
        model,
        init_pars,
        par_bounds,
        fixed_params,
        calctype,
        return_tail_probs,
        return_expected,
        return_expected_set,
    ]
    print('data: ',data)
    print('expected data: ',model.expected_data(init_pars))
    print('init_pars: ',init_pars)

    #bestfit_pars, twice_nll = pyhf.infer.mle.fit(data, model, return_fitted_val=True)
    fit_result = pyhf.infer.mle.fit(
        data=data,
        pdf=model,
        init_pars=init_pars,
        par_bounds=par_bounds,
        fixed_params=fixed_params,
        return_uncertainties=True,
    )
    print('bestfit_pars: ', fit_result)

    print('par oder: ', model.config.par_order)
    print('par bounds: ', par_bounds)

    starmap_args = zip(
        poi_values, *[[arg] * len(poi_values) for arg in other_args]
    )
    starmap_kwargs = [kwargs] * len(poi_values)
    #results = [pyhf.infer.hypotest(poi_value, data, model, init_pars=init_pars, par_bounds=par_bounds, fixed_params=fixed_params, calctype='asymptotics', return_tail_probs=return_tail_probs, return_expected=return_expected, return_expected_set=return_expected_set, **kwargs) for poi_value in poi_values]
    with multiprocessing.pool.Pool() as pool:
        results = starmap_with_kwargs(
            pool, pyhf.infer.hypotest, starmap_args, starmap_kwargs
        )
    cls_observed = []
    if return_tail_probs:
        tail_probs = []
    if return_expected:
        cls_expected = []
    if return_expected_set:
        cls_expected_set = []
    for result in results:
        if len(result) > 1:
            i = 0
            cls_observed.append(result[i])
            i += 1
            if return_tail_probs:
                tail_probs.append(result[i])
                i += 1
            if return_expected:
                cls_expected.append(result[i])
                i += 1
            if return_expected_set:
                cls_expected_set.append(result[i])
                i += 1
        else:
            cls_observed.append(result)
    return_values = [np.array(poi_values), np.array(cls_observed)]
    if return_tail_probs:
        return_values.append(np.array(tail_probs).T)
    if return_expected:
        return_values.append(np.array(cls_expected))
    if return_expected_set:
        return_values.append(np.array(cls_expected_set).T)
    return return_values


def poi_upper_limit(poi, cls, cl=0.95):
    return np.interp(1 - cl, cls[::-1], poi[::-1])

