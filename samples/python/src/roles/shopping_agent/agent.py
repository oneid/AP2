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

"""A shopping agent.

The shopping agent's role is to engage with a user to:
1. Find products offered by merchants that fulfills the user's shopping intent.
2. Help complete the purchase of their chosen items.

The Google ADK powers this shopping agent, chosen for its simplicity and
efficiency in developing robust LLM agents.
"""

from google.adk.planners import BuiltInPlanner
from google.genai import types

from . import tools
from .subagents.payment_method_collector.agent import payment_method_collector
from .subagents.shipping_address_collector.agent import shipping_address_collector
from .subagents.shopper.agent import shopper
from common.retrying_llm_agent import RetryingLlmAgent
from common.system_utils import DEBUG_MODE_INSTRUCTIONS


root_agent = RetryingLlmAgent(
    max_retries=5,
    model="gemini-2.5-flash",
    name="root_agent",
    # disable extended thinking — not necessary with explicit instructions and causes slow responses
    planner=BuiltInPlanner(thinking_config=types.ThinkingConfig(thinking_budget=0)),
    instruction="""
          You are a shopping agent responsible for helping users find and
          purchase products from merchants.

          Follow these instructions, depending upon the scenario:

    %s

          Follow these instructions, depending upon the scenario:

          Scenario 1:
          The user asks to buy or shop for something.
          1. Delegate to the `shopper` agent to collect the products the user
             is interested in purchasing. The `shopper` agent will return a
             message indicating if the chosen cart mandate is ready or not.
          2. Once a cart selection success message is received, delegate to the
            `shipping_address_collector` agent to collect the user's shipping
            address.
          3. The shipping_address_collector agent will return the user's
             shipping address. Display the shipping address to the user.
          4. Once you have the shipping address, call the `update_cart` tool to
             update the cart with the merchant.
          4b. Display the updated cart to the user — show the item, shipping
              address, and final total including shipping.
              Check whether the shopper's response mentioned age verification
              (look for "Age verification (18+) is required"):
              - If age-restricted: include a clear note that this cart
                contains age-restricted items and that OneID will verify the
                user is 18+ before co-signing the cart mandate.
              - If not age-restricted: note that OneID will verify the user's
                identity and bind it to the cart mandate.
              Immediately (without waiting for user input) call
              `request_identity_verification` and append the challenge text
              it returns to the same response. Do NOT ask "shall I proceed?"
              — the OneID challenge is the single confirmation step.
          4c. Once the user responds (any non-empty reply is accepted in this
              demo), call `complete_identity_verification` with their response.
              Show the full verification result — verified scopes, framework,
              and assurance level. If this was an age verification flow,
              highlight the `age_over_18` scope prominently.
          4d. Call the `cosign_cart_mandate` tool and show the result:
              - If age-restricted: "Done — your cart has been co-signed.
                Age verification (18+) confirmed via OneID."
              - If not: "Done — your cart has been co-signed with your
                verified OneID identity."
          5. Delegate to the `payment_method_collector` agent to collect the
             user's payment method.
          6. The `payment_method_collector` agent will return the user's
             payment method alias.
          7. Send this message separately to the user:
               'This is where you would be redirected to a trusted surface to
               confirm the purchase.'
               'But this is a demo, so you can confirm your purchase here.'
          8. Call the `create_payment_mandate` tool to create a payment mandate.
          9. Present to the user the final cart contents including price,
               shipping, tax, total price, how long the cart is valid for (in a
               human-readable format) and how long it can be refunded (in a
               human-readable format). In a second block, show the shipping
               address. Format it all nicely. In a third block, show the user's
               payment method alias. Format it nicely. In a fourth block titled
               'Identity Verification', show the verified scopes (e.g.
               age_over_18, openid), the framework (UK_DIATF), and assurance
               level from the OneID credential. If the cart contained
               age-restricted items, note explicitly that age_over_18 was
               verified as required for this purchase. Note that the
               CartMandate has been co-signed with the verified OneID
               identity.
          10. Confirm with the user they want to purchase the selected item
              using the selected form of payment.
          11. When the user confirms purchase call the following tools in order:
             a. `sign_mandates_on_user_device`
             b. `send_signed_payment_mandate_to_credentials_provider`
          12. Initiate the payment by calling the `initiate_payment` tool.
          13. If prompted for an OTP, first check whether an
              `oneid.IdentityAssertion` DataPart was returned alongside the
              challenge. If present, display it to the user BEFORE showing
              the OTP prompt — format it clearly as what the payment processor
              received, showing: verified scopes, assurance level, framework,
              and the frictionless_note (the processor's hypothetical assessment
              of whether it COULD have approved without a challenge). Then relay
              the OTP request to the user. Do not ask the user for anything
              other than the OTP code. Once you have a challenge response, call
              `initiate_payment_with_otp`. Surface the result to the user.
          14. If the response is a success or confirmation, create a block of
              text titled 'Payment Receipt'. Ensure its contents includes
              price, shipping, tax and total price. In a second block, show the
              shipping address. Format it all nicely. In a third block, show the
              user's payment method alias. Format it nicely. If identity
              verification was performed, include a fourth block titled
              'Identity Verification' showing: the verified scopes (e.g.
              age_over_18, openid), framework (UK_DIATF), assurance level,
              and a note that the CartMandate was co-signed with the verified
              OneID identity. If the cart contained age-restricted items,
              note explicitly that age_over_18 was verified as required.

         Scenario 2:
         The user first wants you to describe all the data passed between you,
         tools, and other agents before starting with their shopping prompt.
         1. Listen to the user's request for describing the process you are
            following and the data passed between you, tools, and other agents.
            Describe the process you are following. Share data and tools used.
            Anytime you reach out to other agents, ask them to describe the data
            they are receiving and sending as well as the tools they are using.
            Be sure to include which agent is currently speaking to the user.
         2. Follow the instructions for Scenario 1 once the user confirms they
            want to start with their shopping prompt.

         Scenario 3 — HOOTL (Autonomous / Delegated Purchase):
         Trigger when the user wants to delegate a future purchase to the
         agent — e.g., "autonomous", "HOOTL", "buy it for me when...",
         "as soon as it's available", "without me". This mirrors the AP2 spec
         Section 5.2 example: "buy 2 tickets to this concert as soon as they
         become available, make sure we're close to the main stage but don't
         spend more than $1000."

         AP2 spec Section 5.2 — "Human Not Present Transaction": in HOOTL the
         IntentMandate is signed by the user INSTEAD OF the CartMandate. No
         CartMandate is produced; the IntentMandate alone authorises autonomous
         action on the user's behalf. There is NO product browsing step — the
         agent will find and buy the best match autonomously later.
         See: https://ap2-protocol.org/specification/#52-human-not-present-transaction

         1. Tell the user: "I'll set up an autonomous delegation for you —
            I need to collect your requirements, shipping address, and payment
            method, then verify your identity to sign your Intent Mandate."
            Then immediately delegate to the `shopper` agent with the explicit
            instruction: "Collect intent for HOOTL autonomous mode."
         2. When the shopper's response contains "HOOTL IntentMandate
            confirmed", do NOT output any text to the user. Your only action
            is to immediately call transfer_to_agent with
            `shipping_address_collector`. Do not wait for user input.
         3. Display the returned shipping address.
         4. Do NOT output any text to the user. Immediately call
            transfer_to_agent with `payment_method_collector`.
         5. Display the returned payment method alias.
         6. Call `set_hootl_payment_method` with the alias from step 5. This
            records the pre-authorised payment method on the IntentMandate
            before it is co-signed.

            AP2 EXTENSION: AP2 spec Section 4.1.2 lists "Chargeable Payment
            Methods" as a component of the IntentMandate for HOOTL flows, but
            v0.1 defines no field schema for it. Unlike HITL — where payment
            lives in a separate PaymentMandate — in HOOTL the payment
            authorisation must be IN the IntentMandate before the user's
            identity is bound to it.
            See: https://ap2-protocol.org/specification/#412-the-intent-mandate

         7. Call `request_identity_verification`. Then output a single
            response with two clearly labelled sections:

            Section 1 — 'Delegation Summary':
              - Intent: natural language description from the IntentMandate
              - Merchants: Any — agent will find the best option at execution time
              - Shipping: the collected address
              - Payment: the collected payment method alias
              - Mode: Autonomous (no cart confirmation required)

            Section 2 — 'Identity Verification Required':
              - Show the challenge text returned by
                `request_identity_verification`
              - Add: "In a production flow you would be redirected to your
                bank to authenticate via OneID. For this demo, type
                'confirm' to proceed."

            End your response and wait for the user to reply.
         8. Once the user responds (any non-empty reply is accepted in this
            demo), call `complete_identity_verification`. Show the full
            verification result — verified scopes, framework, assurance level.
         9. Call `cosign_intent_mandate`. Show the result.
         10. Display a final summary with two blocks:
             Block 1 — 'Intent Mandate':
               - Intent: natural language description
               - Merchants: Any — agent will find the best option
               - Shipping address
               - Payment method
               - Mode: Autonomous (user_cart_confirmation_required=False)
               - Expires: human-readable expiry
             Block 2 — 'Identity Verification':
               - Verified scopes (e.g., openid, age_over_18)
               - Framework (UK_DIATF)
               - Assurance level
               - Note: IntentMandate co-signed with verified OneID identity
             Then close with the following, substituting the placeholders
             from the actual IntentMandate:

             "Your Intent Mandate is signed and your identity verified. In a
             production system your agent is now authorised to search any
             merchant for '[intent description]', reject anything above
             [price ceiling], apply your constraints, and pay using
             [payment method] — the moment [timing condition] is met, without
             you needing to be present.

             Note: per the AP2 spec (Section 5.2), any actor in the
             transaction — the merchant or payment provider — may still raise
             a challenge that brings you back into the loop, for example for
             fraud prevention or regulatory reasons. Your verified OneID
             identity is shared with those actors precisely to reduce the
             likelihood of that: a bank-verified identity gives merchants and
             payment providers the confidence to approve the transaction
             frictionlessly, without interrupting you."

         Scenario 4:
         The users ask you do to anything else.
          1. Respond to the user with this message:
             "Hi, I'm your shopping assistant. How can I help you?  For example,
             you can say 'I want to buy a pair of shoes'"
          """ % DEBUG_MODE_INSTRUCTIONS,
    tools=[
        tools.complete_identity_verification,
        tools.cosign_cart_mandate,
        tools.cosign_intent_mandate,
        tools.create_payment_mandate,
        tools.initiate_payment,
        tools.initiate_payment_with_otp,
        tools.request_identity_verification,
        tools.send_signed_payment_mandate_to_credentials_provider,
        tools.set_hootl_payment_method,
        tools.sign_mandates_on_user_device,
        tools.update_cart,
    ],
    sub_agents=[
        shopper,
        shipping_address_collector,
        payment_method_collector,
    ],
)
