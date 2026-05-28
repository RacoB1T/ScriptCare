import json


def fix_broken_generated_json(json_str: str) -> str:
    """Fix malformed JSON by closing unclosed braces/brackets.

    If the original string can be loaded by json.loads(), returns it unchanged.
    Otherwise removes trailing content after the last comma and appends needed
    closing characters.
    """

    def find_unclosed(s):
        unclosed = []
        inside_string = False
        escape_next = False
        for char in s:
            if inside_string:
                if escape_next:
                    escape_next = False
                elif char == '\\':
                    escape_next = True
                elif char == '"':
                    inside_string = False
            else:
                if char == '"':
                    inside_string = True
                elif char in '{[':
                    unclosed.append(char)
                elif char in '}]':
                    if unclosed and (
                        (char == '}' and unclosed[-1] == '{')
                        or (char == ']' and unclosed[-1] == '[')
                    ):
                        unclosed.pop()
        return unclosed

    try:
        json.loads(json_str)
        return json_str
    except json.JSONDecodeError:
        pass

    last_comma_index = json_str.rfind(',')
    if last_comma_index != -1:
        json_str = json_str[:last_comma_index]

    unclosed_elements = find_unclosed(json_str)
    closing_map = {'{': '}', '[': ']'}
    for open_char in reversed(unclosed_elements):
        json_str += closing_map[open_char]

    return json_str
