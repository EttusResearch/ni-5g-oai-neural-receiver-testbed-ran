import yaml
import os
import numpy as np
import pandas as pd
import functools
import string
import json

DATAPATH_TEMPLATES = {
    "simulation": {
        "lte_link_sim": string.Template(
            "data-ebn0-$ebn0_db-ch-$channel_model-prb-$num_prbs-mod-$modulation-sto-$sample_timing_offset-cfo-$cfo_hz"
        ),
        "sionna": string.Template(
            "data-ebn0-$ebn0_db-ch-$channel_model-prb-$num_prbs-mod-$modulation"
        ),
    },
    "real_world": {
        "lte_link_sim": string.Template(
            "data-tx_gain-$tx_gain-ch-$channel_model-prb-$num_prbs-mod-$modulation"
        ),
    },
}


def read_main_config_file_json(main_config_file: str) -> dict:
    """
    Reads main config file.
    """

    # read general parameter set from yaml config file
    with open(main_config_file, "r") as file:
        main_config = json.load(file)

    return main_config


def read_main_config_file(main_config_file: str) -> dict:
    """
    Reads main config file.
    """

    # read general parameter set from yaml config file
    with open(main_config_file, "r") as file:
        main_config = yaml.load(file, Loader=yaml.Loader)

    return main_config


def read_default_config_file(default_config_file: str) -> dict:
    """
    Reads default link simulator config file.
    """

    # read default link simulator config file
    with open(default_config_file, "r") as file:
        default_config = yaml.load(file, Loader=yaml.Loader)

    return default_config


def generate_link_sim_configs(
    main_config_file: str,
    config_domain: str,
    print_possible_configs: bool,
    dataset_type: str = "",
    simulator: str = "",
) -> tuple[dict, list]:
    """
    Reads main config file and generates list of link simulator
    configurations as a cross-product of specified systematic variation
    ranges.
    """

    if config_domain not in [
        "data_acq",
        "preprocessing",
        "stats_compilation",
        "tx_waveform_generation",
        "rf_data_recording",
        "rx_waveform_processing",
    ]:
        raise Exception(
            f"Invalid main config domain provided ('{config_domain}')! Supported values: 'data_acq', 'preprocessing', 'stats_compilation', 'tx_waveform_generation', 'rf_data_recording', 'rx_waveform_processing'."
        )

    # read available YAML config files
    main_config = read_main_config_file(main_config_file)

    # retrieve dicts for systematic variations
    if config_domain != "preprocessing":
        systematic_var_dict = main_config[config_domain]["systematic_variations"]
        link_sim_config_base = read_default_config_file(
            main_config["general"]["default_config_path"]
        )
    else:
        link_sim_config_base = read_default_config_file(
            main_config["general"]["default_config_path"][dataset_type][simulator]
        )
        systematic_var_dict = main_config[config_domain][dataset_type][simulator][
            "systematic_variations"
        ]

    # update general parameters from subsection
    for key, value in main_config[config_domain].items():
        if key in link_sim_config_base.keys():
            link_sim_config_base[key] = main_config[config_domain][key]

    # -----------------------------------------------------------------
    # --------------------- systematic variations ---------------------
    # -----------------------------------------------------------------
    # check whether dict for systematic variations is filled at all
    if bool(systematic_var_dict):
        for key, value in systematic_var_dict.items():
            if not value:
                raise Exception(
                    f"Systematic variation config field '{key}' is not filled!"
                )

    # preallocate list to collect pandas data frames
    systematic_var_frames = []

    for key, value in systematic_var_dict.items():
        if value["type"] == "range":
            # create array from range parameters
            target_value = np.arange(*tuple(value["value"]))
        else:
            target_value = np.array(value["value"])

        # collect all data frames in a list
        systematic_var_frames.append(pd.DataFrame({key: target_value}))

    # create cross-product of all single systematic variation data frames
    cross_prod_systematic_var = functools.reduce(
        lambda df1, df2: pd.merge(df1, df2, how="cross"), systematic_var_frames
    )

    if print_possible_configs:
        print(
            f"Generated cross-product of systematic variations for configuration: {dataset_type} - {simulator}"
        )
        print(cross_prod_systematic_var)

    # preallocate lists to collect link simulator configs with
    # systematic systematic variations
    link_sim_systematic_var_config = []

    # create list of all possible link simulator configurations
    for i in range(len(cross_prod_systematic_var.index)):
        # copy original link simulator config
        config = dict(link_sim_config_base)
        # new values from systematic variations
        systematic_var_row = cross_prod_systematic_var.iloc[i].to_dict()
        # update link simulator config
        config.update(systematic_var_row)
        # append to list
        link_sim_systematic_var_config.append(config)

    # preallocate lists to collect full link simulator configs
    # (systematic and random variations)
    link_sim_configs_complete = []

    if config_domain == "data_acq" or config_domain == "tx_waveform_generation":
        # -----------------------------------------------------------
        # -------------------- random variations --------------------
        # -----------------------------------------------------------

        # check whether dict for random variations exist at all
        if "random_variations" in main_config[config_domain]:

            # flag whether to fill random parameters
            fill_random_parameters = True

            # retrieve dicts for random variations
            random_var_dict = main_config[config_domain]["random_variations"]
            # check whether dict for random variations is filled at all
            if bool(random_var_dict):
                for key, value in random_var_dict.items():
                    if not value:
                        raise Exception(
                            f"Random variation config field '{key}' is not filled!"
                        )
            else:
                fill_random_parameters = False
        else:
            fill_random_parameters = False

        # number of Monte Carlo simulation (frames) per systematic variation
        max_mc_iter = main_config[config_domain]["max_mc_iter"]

        # update link simulator config files with random variations
        for config_var in link_sim_systematic_var_config:

            link_sim_configs_per_systematic_var = []

            for _ in range(max_mc_iter):
                # copy original link simulator config
                config = dict(config_var)

                # only replace random parameters if sub-dictionary "random_variations" is filled
                if fill_random_parameters:
                    # create empty random variation dict
                    random_var = {}
                    # sample random variations
                    for key, value in random_var_dict.items():
                        if random_var_dict[key]["type"] == "list":
                            random_var[key] = np.random.choice(
                                random_var_dict[key]["value"]
                            )
                        elif random_var_dict[key]["type"] == "min_max":
                            min = random_var_dict[key]["value"][0]
                            max = random_var_dict[key]["value"][1]
                            # transform from uniform random integer sampling using range parameters
                            random_var[key] = np.random.uniform(min, max)
                        else:
                            invalid_type = random_var_dict[key]["type"]
                            raise Exception(
                                f"Random variation config field type '{invalid_type}' is invalid!"
                            )
                    # update base configuration with randomly sampled values
                    config.update(random_var)
                # append updated configuration to list
                link_sim_configs_per_systematic_var.append(config)

            link_sim_configs_complete.append(link_sim_configs_per_systematic_var)

    else:
        # assign systematic link simulator configs without random variations
        link_sim_configs_complete = [
            [link_sim_systematic_var_config[i]]
            for i in range(len(link_sim_systematic_var_config))
        ]

    return main_config, link_sim_configs_complete


if __name__ == "__main__":

    config_file = (
        "~/lti-6g-sw/link-simulators/basic-lte-ofdm/python/configs/main_config.yaml"
    )
    main_config, link_sim_configs_complete = generate_link_sim_configs(
        config_file, config_domain="preprocessing", print_possible_configs=True
    )

    print(
        "Generated",
        np.prod(np.shape(link_sim_configs_complete)),
        "different complete link simulator configs in total!",
    )
