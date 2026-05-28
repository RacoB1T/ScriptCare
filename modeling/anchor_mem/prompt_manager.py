"""Prompt template manager — adapted from AnchorMem.

Auto-discovers prompt templates from the `prompts/` directory relative to this file.
Each template file must export a `prompt_template` variable (str or list of role dicts).
"""

import os
import importlib.util
from string import Template
from typing import Dict, List, Union, Any
from dataclasses import dataclass, field

import logging
logger = logging.getLogger(__name__)


@dataclass
class PromptTemplateManager:
    role_mapping: Dict[str, str] = field(
        default_factory=lambda: {"system": "system", "user": "user",
                                 "assistant": "assistant"},
    )
    templates: Dict[str, Union[Template, List[Dict[str, Any]]]] = field(
        init=False, default_factory=dict,
    )

    def __post_init__(self) -> None:
        current_file_path = os.path.abspath(__file__)
        package_dir = os.path.dirname(current_file_path)
        self.templates_dir = os.path.join(package_dir, "prompts")
        self._load_templates()

    def _load_templates(self) -> None:
        if not os.path.exists(self.templates_dir):
            raise FileNotFoundError(
                f"Templates directory '{self.templates_dir}' does not exist.")

        logger.info(f"Loading templates from: {self.templates_dir}")
        for filename in sorted(os.listdir(self.templates_dir)):
            if filename.endswith(".py") and filename != "__init__.py":
                script_name = os.path.splitext(filename)[0]
                script_path = os.path.join(self.templates_dir, filename)

                try:
                    module_name = f"prompt_templates.{script_name}"
                    spec = importlib.util.spec_from_file_location(
                        module_name, script_path)
                    if spec is None or spec.loader is None:
                        raise ImportError(
                            f"Cannot load spec from '{script_path}'.")
                    module = importlib.util.module_from_spec(spec)
                    spec.loader.exec_module(module)

                    if not hasattr(module, "prompt_template"):
                        raise AttributeError(
                            f"Module '{module_name}' does not define "
                            f"'prompt_template'.")

                    prompt_template = module.prompt_template

                    if isinstance(prompt_template, Template):
                        self.templates[script_name] = prompt_template
                    elif isinstance(prompt_template, str):
                        self.templates[script_name] = Template(prompt_template)
                    elif isinstance(prompt_template, list) and all(
                        isinstance(item, dict)
                        and "role" in item
                        and "content" in item
                        for item in prompt_template
                    ):
                        for item in prompt_template:
                            item["role"] = self.role_mapping.get(
                                item["role"], item["role"])
                            item["content"] = (
                                item["content"]
                                if isinstance(item["content"], Template)
                                else Template(item["content"])
                            )
                        self.templates[script_name] = prompt_template
                    else:
                        raise TypeError(
                            f"Invalid prompt_template format in "
                            f"'{module_name}.py'.")

                except Exception as e:
                    logger.error(
                        f"Failed to load template '{script_name}': {e}")
                    raise

    def render(self, name: str, **kwargs) -> Union[str, List[Dict[str, Any]]]:
        template = self.get_template(name)
        if isinstance(template, Template):
            try:
                return template.substitute(**kwargs)
            except KeyError as e:
                raise ValueError(
                    f"Missing variable for template '{name}': {e}")
        elif isinstance(template, list):
            try:
                return [
                    {"role": item["role"],
                     "content": item["content"].substitute(**kwargs)}
                    for item in template
                ]
            except KeyError as e:
                raise ValueError(
                    f"Missing variable in chat history template '{name}': {e}")
        return template

    def get_template(self, name: str) -> Union[Template, List[Dict]]:
        if name not in self.templates:
            raise KeyError(f"Template '{name}' not found.")
        return self.templates[name]

    def is_template_name_valid(self, name: str) -> bool:
        return name in self.templates

    def list_template_names(self) -> List[str]:
        return list(self.templates.keys())
