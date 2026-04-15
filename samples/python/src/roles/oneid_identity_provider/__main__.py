"""OneID Identity Provider Agent — port 8004."""

from collections.abc import Sequence

from absl import app
from roles.oneid_identity_provider.agent_executor import OneIDIdentityProviderExecutor
from common import server

AGENT_PORT = 8004


def main(argv: Sequence[str]) -> None:
  agent_card = server.load_local_agent_card(__file__)
  server.run_agent_blocking(
      port=AGENT_PORT,
      agent_card=agent_card,
      executor=OneIDIdentityProviderExecutor(agent_card.capabilities.extensions),
      rpc_url="/a2a/oneid_identity_provider",
  )


if __name__ == "__main__":
  app.run(main)
