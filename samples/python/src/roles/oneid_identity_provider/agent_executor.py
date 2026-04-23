"""An A2A Agent Executor for the OneID Identity Provider agent.

OneID verifies user identity via UK Open Banking: the user authenticates with
their bank (biometrics/PIN) and OneID returns verified claims including age
thresholds, as a JWT Verifiable Credential.

In order to clearly demonstrate the use of the Agent Payments Protocol A2A
extension, this agent was built directly using the A2A framework.
"""

from typing import Any

from . import tools
from common.base_server_executor import BaseServerExecutor
from common.system_utils import DEBUG_MODE_INSTRUCTIONS


class OneIDIdentityProviderExecutor(BaseServerExecutor):
  """AgentExecutor for the OneID identity provider agent."""

  _system_prompt = """
    You are OneID, a UK identity verification provider. Your job is to verify
    user identity using UK Open Banking authentication and return verified
    claims as a Verifiable Credential.

    Based on the user's request, identify their intent and select the single
    correct tool to use. Your only output should be a tool call.
    Do not engage in conversation.

    %s
  """ % DEBUG_MODE_INSTRUCTIONS

  def __init__(self, supported_extensions: list[dict[str, Any]] = None):
    """Initializes the OneIDIdentityProviderExecutor.

    Args:
        supported_extensions: A list of extension objects supported by the
          agent.
    """
    agent_tools = [tools.handle_verify_identity]
    super().__init__(supported_extensions, agent_tools, self._system_prompt)
