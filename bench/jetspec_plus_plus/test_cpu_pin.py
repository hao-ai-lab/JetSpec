"""Serving must plan ranges the job can actually apply, before starting GPU workers."""
import os

import pytest

from bench.jetspec_plus_plus import speedup
from jetspec.engines.jetspec_plus_plus.launch.flags import generate_parser
from jetspec.engines.jetspec_plus_plus.serving.cpu_affinity import plan_cpu_pin


@pytest.fixture
def plan(tmp_path, monkeypatch):
    for node, cpus in enumerate(('0-31', '32-63')):
        for path, value in ((f'devices/system/node/node{node}/cpulist', cpus),
                            (f'bus/pci/devices/gpu{node}/numa_node', str(node))):
            file = tmp_path / path
            file.parent.mkdir(parents=True)
            file.write_text(value)

    def resolve(allowed, buses=('gpu0', 'gpu0'), mode='auto'):
        monkeypatch.setattr(os, 'sched_getaffinity', lambda pid: set(allowed), raising=False)
        return plan_cpu_pin(mode, ['a', 'b'], 'pair', 2, sysfs=tmp_path, pci_buses=buses)
    return resolve


def test_auto_reserves_host_cpus_before_intersecting_with_the_job(plan):
    assert plan(range(32))['spec'] == '12-21;22-31'
    assert plan(range(24, 32))['spec'] == '24-27;28-31'
    assert plan([12, 13, 14, 15, 22, 23])['spec'] == '12-13;14-15'
    assert plan(range(30, 48), ('gpu0', 'gpu1'))['spec'] == '30-31;44-47'


def test_auto_disables_the_whole_plan_when_one_rank_cannot_pin(plan):
    with pytest.warns(RuntimeWarning, match='NUMA node 1'):
        fallback = plan(range(32), ('gpu0', 'gpu1'))
    assert fallback == plan([], mode='off')
    assert plan([], mode='0-1;2-3')['spec'] == '0-1;2-3'


@pytest.mark.parametrize('mode', ['auto', 'off', '12-15;20-23'])
def test_readme_commands_preserve_cpu_pin(mode):
    assert generate_parser().parse_args(['--cpu-pin', mode, 'hello']).cpu_pin == mode
    args = speedup.parser().parse_args(['--cpu-pin', mode])
    for schedule, expected in [('ar', mode.split(';')[0]), ('j1-r0', mode)]:
        command = speedup.engine_command(args, schedule, 'out.json')
        assert command[command.index('--cpu-pin') + 1] == expected
