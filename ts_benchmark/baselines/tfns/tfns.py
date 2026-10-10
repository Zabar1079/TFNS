import torch
import torch.nn as nn
from ts_benchmark.baselines.deep_forecasting_model_base import DeepForecastingModelBase
from ts_benchmark.baselines.tfns.model.TFNS_model import TFNS as TFNS_Model


from .defaults import MODEL_HYPER_PARAMS, MODEL_HYPER_PARAMS_TFNS


class TFNS(DeepForecastingModelBase):


    def __init__(self, **kwargs):
        super(TFNS, self).__init__(MODEL_HYPER_PARAMS_TFNS, **kwargs)

    @property
    def model_name(self):
        return "TFNS"

    def _init_model(self):
        return TFNS_Model(self.config)

    def _process(self, input, target, input_mark, target_mark):
        output = self.model(input)
        target = target[:, -self.config.horizon:, :]
        output = output[:, -self.config.horizon:, :]
        return {"output": output}
