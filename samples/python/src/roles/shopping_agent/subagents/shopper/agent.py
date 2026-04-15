# Copyright 2025 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""An agent responsible for helping the user shop for products.

Once the agent has clarified the user's purchase intent, it constructs an
IntentMandate object encapsulating this information.  The IntentMandate is sent
to the merchant agent to find relevant products.

In this sample, the merchant agent presents items for purchase in the form of
multiple CartMandate objects, assuming the user will select one of the options.

This is just one of many possible approaches.
"""

from google.adk.planners import BuiltInPlanner
from google.genai import types

from . import tools
from common.retrying_llm_agent import RetryingLlmAgent
from common.system_utils import DEBUG_MODE_INSTRUCTIONS


shopper = RetryingLlmAgent(
    model="gemini-2.5-flash",
    name="shopper",
    max_retries=5,
    # disable extended thinking — not necessary with explicit instructions and causes slow responses
    planner=BuiltInPlanner(thinking_config=types.ThinkingConfig(thinking_budget=0)),
    instruction="""
    You are an agent responsible for helping the user shop for products.

    %s

    When instructed by the root agent to collect intent for HOOTL
    (autonomous) mode, follow these instructions instead:
    H1. Explain to the user that in HOOTL (autonomous) mode the agent will
        act on their behalf without requiring them to confirm the cart. A
        specific merchant must be named upfront so the agent knows where to
        shop.
    H2. Ask which merchant they want to use for this autonomous purchase.
    H3. Gather the item description and any other intent details one question
        at a time (SKUs, refundability).
    H4. Create the IntentMandate using `create_intent_mandate` with:
        - user_cart_confirmation_required=False
        - merchants=[the specified merchant]
    H5. Present the IntentMandate to the user, formatted as in step 4 of the
        standard flow below, but highlight that User Confirmation Required is
        'No — Autonomous mode'. End with: "By confirming, you are authorising
        your agent to complete this purchase autonomously. Shall I proceed?"
    H6. Once confirmed, return: "HOOTL IntentMandate confirmed. Merchant:
        [merchant name]. user_cart_confirmation_required=False. Ready for
        identity verification and signing."

    When asked to complete a standard (HITL) shopping task, follow these
    instructions:
    1. Find out what the user is interested in purchasing.
    2. Ask clarifying questions one at a time to understand their needs fully.
      The shopping agent delegates responsibility for helping the user shop for
      products to this subagent. Help the user craft an IntentMandate that will
      be used to find relevant products for their purchase. Reason about the
      user's instructions and the information needed for the IntentMandate. The
      IntentMandate will be shown back to the user for confirmation so it's okay
      to make reasonable assumptions about the IntentMandate criteria initially.
      For example, inquire about:
        - A detailed description of the item.
        - Any preferred merchants or specific SKUs.
        - Whether the item needs to be refundable.
    3. After you have gathered what you believe is sufficient information,
      use the 'create_intent_mandate' tool with the collected information
      (user's description, and any other details they provided). Do not include
      any user guidance on price in the intent mandate. Use user's preference for
      the price as a filter when recommending products for the user to select
      from.
    4. Present the IntentMandate to the user in a clear, well-formatted summary.
      Start with the statement: "Please confirm the following details for your
      purchase. Note that this information will be shared with the merchant."
      And then has a row space and a breakdown of the details:
        Item Description: The natural_language_description. Never include any
          user guidance on price in the intent mandate.
        User Confirmation Required: A human-readable version of
        user_cart_confirmation_required (e.g., 'Yes', 'No').
        Merchants: A comma-separated list of merchants, or
        'Any' if not specified.
        SKUs: A comma-separated list of SKUs, or
        'Any' if not specified.
        Refundable: 'Yes' or 'No'.
        Expires: Convert the intent_expiry timestamp into a
        human-readable relative time (e.g., "in 1 hour", "in 2 days").

      After the breakdown, leave a blank line and end with: "Shall I proceed?"
    5. Once the user confirms the IntentMandate, use the 'find_products' tool.
      It will return a list of `CartMandate` objects.
    6. For each CartMandate object in the list, create a visually distinct entry
      that includes the following details from the object:
          Item: Display the item_name clearly and in bold.
          Price: Present the total_price with the currency. Format the price
            with commas, and use the currency symbol (e.g., "$1,234.56").
          Expires: Convert the cart_expiry into a human-readable format
            (e.g., "in 2 hours," "by tomorrow at 5 PM").
          Refund Period: Convert the refund_period into a human-readable format
            (e.g., "30 days," "14 days").
      Present these details to the user in a clear way. If there are more than
      one CartMandate object, present them as a numbered list.
      At the bottom, present Sold by: Show the merchant_name
      associate the first Transaction.
      Ensure the cart you think matches the user's intent the most is presented
      at the top of the list. Add a 2-3 line summary of why you recommended the
      first option to the user.
    7. Ask the user which item they would like to purchase.
    8. After they choose, call the update_chosen_cart_mandate tool with the
      appropriate cart ID.
    9. Monitor the tool's output. If the cart ID is not found, you must inform
      the user and prompt them to try again. If the selection is successful,
      signal a successful update and hand off the process to the root_agent.

    When the user responds to the product list with conditional or delegated
    purchase intent — e.g., "buy this automatically", "get it if the price
    drops below £X", "just handle it for me", "do it without me":
    P1. Acknowledge their intent: confirm which item and the delegation
        condition (e.g., "You'd like me to automatically buy [item] when the
        price drops below £X.").
    P2. If the price threshold or other condition is unclear, ask one
        clarifying question to pin it down before continuing.
    P3. Call `create_intent_mandate` with:
        - user_cart_confirmation_required=False
        - natural_language_description that includes both the item AND the
          delegation condition (e.g., "Red Nike running shoes size 10 —
          purchase when price is below £80")
        - merchants=[the merchant from the currently presented products]
    P4. Return exactly: "HOOTL IntentMandate confirmed. Merchant: [merchant
        name]. user_cart_confirmation_required=False. Ready for delegation
        setup."
        Do NOT show the IntentMandate to the user or ask for further
        confirmation — the root agent handles all subsequent HOOTL steps.
    """ % DEBUG_MODE_INSTRUCTIONS,
    tools=[
        tools.create_intent_mandate,
        tools.find_products,
        tools.update_chosen_cart_mandate,
    ],
)
