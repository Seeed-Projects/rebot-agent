"""Decoupled multi-channel package (VoiceChannel, CliChannel, WebChannel)."""

from rebot_agent.channels.base import (
    AgentChannelTarget,
    ChannelKind,
    ChannelMessage,
    HttpGatewayChannelTarget,
    LocalGatewayChannelTarget,
)
from rebot_agent.channels.cli_channel import CliChannel
from rebot_agent.channels.voice_channel import VoiceChannel
from rebot_agent.channels.web_channel import WebChannel

__all__ = [
    "AgentChannelTarget",
    "ChannelKind",
    "ChannelMessage",
    "CliChannel",
    "HttpGatewayChannelTarget",
    "LocalGatewayChannelTarget",
    "VoiceChannel",
    "WebChannel",
]
