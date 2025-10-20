from collections import OrderedDict
from dictor import dictor

import copy

# 从 srunner (Scenario Runner) 中导入路线场景的配置类。
# 每个被解析的路线都会被存储为一个 RouteScenarioConfiguration 对象。
from srunner.scenarioconfigs.route_scenario_configuration import RouteScenarioConfiguration

# 从 Leaderboard 的工具库中导入 RouteParser 类。
# 这个类是专门用来解析 .xml 格式的路线文件的。
from leaderboard.utils.route_parser import RouteParser
from leaderboard.utils.checkpoint_tools import fetch_dict, create_default_json_msg, save_dict

'''
核心功能是读取、管理和迭代所有需要运行的路线（routes）。它负责处理路线文件、场景文件以及每个路线的重复次数
routes_file: 路线文件 (.xml) 的路径。
scenarios_file: 场景定义文件 (.json) 的路径。
self._configs_list: 用于按顺序存储所有待运行的路线配置
self.routes_length: 用于存储每条路线的长度
self._index: 用于追踪当前运行到哪一条路线了
'''
class RouteIndexer():
    def __init__(self, routes_file, scenarios_file, repetitions, scenarios_v2x = None):
        self._routes_file = routes_file
        self._scenarios_file = scenarios_file
        self._scenario_v2x_data = None
        self._repetitions = repetitions
        self._configs_dict = OrderedDict()
        self._configs_list = []
        self.routes_length = []
        self._index = 0

        if scenarios_v2x is not None:
            self._scenario_v2x_data = RouteParser.parse_sceario_v2x_file(scenarios_v2x)
        # retrieve routes
        route_configurations = RouteParser.parse_routes_file(self._routes_file, self._scenarios_file, self._scenario_v2x_data, False)

        self.n_routes = len(route_configurations)
        self.total = self.n_routes*self._repetitions

        for i, config in enumerate(route_configurations):
            for repetition in range(repetitions):
                config.index = i * self._repetitions + repetition
                config.repetition_index = repetition
                self._configs_dict['{}.{}'.format(config.name, repetition)] = copy.copy(config)

        self._configs_list = list(self._configs_dict.items())

    def peek(self):
        return not (self._index >= len(self._configs_list))

    def next(self):
        if self._index >= len(self._configs_list):
            return None

        key, config = self._configs_list[self._index]
        self._index += 1

        print(f"config: {config.town}")
        return config

    def resume(self, endpoint):
        data = fetch_dict(endpoint)

        if data:
            checkpoint_dict = dictor(data, '_checkpoint')
            if checkpoint_dict and 'progress' in checkpoint_dict:
                progress = checkpoint_dict['progress']
                if not progress:
                    current_route = 0
                else:
                    current_route, total_routes = progress
                if current_route <= self.total:
                    self._index = current_route
                else:
                    print('Problem reading checkpoint. Route id {} '
                          'larger than maximum number of routes {}'.format(current_route, self.total))

    def save_state(self, endpoint):
        data = fetch_dict(endpoint)
        if not data:
            data = create_default_json_msg()
        data['_checkpoint']['progress'] = [self._index, self.total]

        save_dict(endpoint, data)
