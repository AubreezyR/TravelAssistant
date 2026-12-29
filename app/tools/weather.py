from app.agent.tool_arguments import ToolArguments


class WeatherArguments(ToolArguments):
    city:str


def get_weather(args:WeatherArguments):
    return(
        {
            "city":args.city,
            "temperature": 22,
            "unit": "C"
        }
    )