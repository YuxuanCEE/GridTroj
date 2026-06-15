from .vvc import VVCTaskRunner
from .ed import EDTaskRunner
from .joint import JointTaskRunner


def get_task_runner(task_name: str):
    if task_name == 'vvc':
        return VVCTaskRunner()
    if task_name == 'ed':
        return EDTaskRunner()
    if task_name == 'joint':
        return JointTaskRunner()
    raise NotImplementedError(f'Task {task_name} not implemented')
