"""从这里组织一次实验。修改 config.py 即可选择方案，无需解析命令行。"""
from config import Config


def setup_device_and_seed(config):
    """选择可用设备并返回 torch.device。若指定 seed，设置随机种子。"""
    raise NotImplementedError("TODO setup_device_and_seed")


def run_experiment(config):
    """检查训练参数，准备设备和数据，创建模型，调用 train.fit。
    用验证集选择模型，方案确定后调用 test.evaluate_test 和绘图函数。
    返回可用于 experiments.py 的一条实验记录。"""
    raise NotImplementedError("TODO run_experiment")


if __name__ == "__main__":
    run_experiment(Config())
