"""Build the corpus without initializing a model or experiment tracker."""

import json

import hydra
from hydra.utils import instantiate

from src.utils.io_utils import read_json, write_json


@hydra.main(version_base=None, config_path="src/configs", config_name="prepare_data")
def main(config):
    dataset = instantiate(config.datasets.train)
    print(dataset.data_dir)
    print(json.dumps(read_json(dataset.data_dir / "statistics.json"), indent=2))
    if config.estimate_with:
        from src.datasets.estimate import estimate_tokens

        pilot = instantiate(config.tokenizer, path=config.estimate_with)
        report = estimate_tokens(instantiate(config.datasets.val), pilot)
        print(json.dumps(report, indent=2))
        write_json(report, dataset.data_dir / "estimate.json")

    if config.tokenize:
        from src.datasets.data_utils import get_dataloaders

        tokenizer = instantiate(config.tokenizer)
        loaders, _ = get_dataloaders(config, "cpu", tokenizer, allow_tokenizer_fit=True)
        for part, loader in loaders.items():
            print(part, read_json(loader.dataset.meta_path))
            print("Batch", next(iter(loader))["input_ids"].shape)


if __name__ == "__main__":
    main()
