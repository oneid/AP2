// Copyright 2025 Google LLC
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     https://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// Package oneid_agent implements an identity verification agent for the AP2
// protocol. It issues simulated SD-JWT-VCs that bind a verified user identity
// to a specific CartMandate and PaymentMandate, replacing the stub in the
// Shopping Agent's sign_mandates_on_user_device step.
package oneid_agent

import (
	"log"

	"github.com/google-agentic-commerce/ap2/samples/go/pkg/common"
)

const systemPrompt = `You are a OneID identity agent. Your role is to verify user identity
and issue a signed authorization credential that binds the user to a specific transaction.

When asked to verify and sign a transaction, call the verify_and_sign tool.
When asked to sign an intent mandate, call the sign_intent tool.`

// OneIDAgentExecutor handles incoming A2A requests for the OneID identity agent.
type OneIDAgentExecutor struct {
	baseExecutor *common.BaseExecutor
}

// NewOneIDAgentExecutor creates a new OneIDAgentExecutor with the given extensions.
func NewOneIDAgentExecutor(extensions []common.Extension) *OneIDAgentExecutor {
	tools := []common.ToolInfo{
		{
			Name:        "verify_and_sign",
			Description: "Verifies user identity and returns a signed SD-JWT-VC binding the user to the provided transaction hashes.",
			Function:    VerifyAndSign,
		},
		{
			Name:        "sign_intent",
			Description: "Verifies user identity and signs an IntentMandate.",
			Function:    SignIntent,
		},
	}

	baseExecutor, err := common.NewBaseExecutor(extensions, tools, systemPrompt)
	if err != nil {
		log.Fatalf("Failed to create OneID base executor: %v", err)
	}

	return &OneIDAgentExecutor{baseExecutor: baseExecutor}
}

// HandleRequest implements common.AgentExecutor.
func (e *OneIDAgentExecutor) HandleRequest(message *common.Message, currentTask *common.Task) (*common.Task, error) {
	return e.baseExecutor.HandleRequestWithTools(message, currentTask, nil)
}
