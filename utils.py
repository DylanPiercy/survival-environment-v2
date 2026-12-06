import yaml


def load_yml(yml_path):
    with open(yml_path) as f:
        json_data = yaml.safe_load(f)
    return json_data
