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

package oneid_agent

import (
	"encoding/base64"
	"encoding/json"
	"fmt"
	"log"
	"time"

	"github.com/google-agentic-commerce/ap2/samples/go/pkg/common"
)

const UserAuthorizationDataKey = "oneid.user_authorization"

var knownShoppingAgents = map[string]bool{
	"trusted_shopping_agent": true,
}

// sdJWTVC is the simulated verifiable credential payload.
// In production this would be a real SD-JWT-VC signed with a OneID private key.
type sdJWTVC struct {
	Type            string   `json:"type"`
	Issuer          string   `json:"issuer"`
	VerifiedEmail   string   `json:"verified_email"`
	TransactionData []string `json:"transaction_data"`
	IssuedAt        int64    `json:"iat"`
	ExpiresAt       int64    `json:"exp"`
}

// VerifyAndSign verifies that the requesting agent is trusted, then issues a
// simulated SD-JWT-VC binding the user's verified identity to the provided
// CartMandate and PaymentMandate hashes.
func VerifyAndSign(dataParts []map[string]interface{}, updater *common.TaskUpdater) error {
	// Validate the calling agent.
	agentID, ok := common.FindDataPart("shopping_agent_id", dataParts)
	if !ok {
		updater.Failed("Unauthorized: missing shopping_agent_id")
		return fmt.Errorf("missing shopping_agent_id")
	}
	agentIDStr := fmt.Sprintf("%v", agentID)
	if !knownShoppingAgents[agentIDStr] {
		log.Printf("Unknown Shopping Agent: %s", agentIDStr)
		updater.Failed(fmt.Sprintf("Unauthorized: unknown agent '%s'", agentIDStr))
		return fmt.Errorf("unknown shopping agent: %s", agentIDStr)
	}

	// Extract the transaction hashes.
	cartHash, ok := common.FindDataPart("oneid.cart_mandate_hash", dataParts)
	if !ok {
		updater.Failed("Missing oneid.cart_mandate_hash")
		return fmt.Errorf("missing oneid.cart_mandate_hash")
	}
	paymentHash, ok := common.FindDataPart("oneid.payment_mandate_hash", dataParts)
	if !ok {
		updater.Failed("Missing oneid.payment_mandate_hash")
		return fmt.Errorf("missing oneid.payment_mandate_hash")
	}

	// Extract the user's email for identity binding.
	userEmail, ok := common.FindDataPart("user_email", dataParts)
	if !ok {
		updater.Failed("Missing user_email")
		return fmt.Errorf("missing user_email")
	}

	log.Printf("Issuing SD-JWT-VC for user %v binding hashes cart=%v payment=%v",
		userEmail, cartHash, paymentHash)

	// Build the simulated SD-JWT-VC.
	now := time.Now().Unix()
	vc := sdJWTVC{
		Type:          "sd-jwt-vc",
		Issuer:        "https://oneid.uk",
		VerifiedEmail: fmt.Sprintf("%v", userEmail),
		TransactionData: []string{
			fmt.Sprintf("%v", cartHash),
			fmt.Sprintf("%v", paymentHash),
		},
		IssuedAt:  now,
		ExpiresAt: now + 3600,
	}

	vcJSON, err := json.Marshal(vc)
	if err != nil {
		updater.Failed(fmt.Sprintf("Failed to marshal VC: %v", err))
		return err
	}

	// Base64url-encode the JSON payload to produce the user_authorization string.
	userAuthorization := base64.RawURLEncoding.EncodeToString(vcJSON)

	updater.AddArtifact([]common.Part{
		{
			Kind: "data",
			Data: map[string]interface{}{
				UserAuthorizationDataKey: userAuthorization,
			},
		},
	})

	updater.Complete()
	log.Printf("SD-JWT-VC issued successfully for user %v", userEmail)
	return nil
}

// SignIntent verifies that the requesting agent is trusted, then issues a
// simulated SD-JWT-VC binding the user's verified identity to the provided
// IntentMandate hash.
func SignIntent(dataParts []map[string]interface{}, updater *common.TaskUpdater) error {
	// Validate the calling agent.
	agentID, ok := common.FindDataPart("shopping_agent_id", dataParts)
	if !ok {
		updater.Failed("Unauthorized: missing shopping_agent_id")
		return fmt.Errorf("missing shopping_agent_id")
	}
	agentIDStr := fmt.Sprintf("%v", agentID)
	if !knownShoppingAgents[agentIDStr] {
		log.Printf("Unknown Shopping Agent: %s", agentIDStr)
		updater.Failed(fmt.Sprintf("Unauthorized: unknown agent '%s'", agentIDStr))
		return fmt.Errorf("unknown shopping agent: %s", agentIDStr)
	}

	// Extract the intent mandate hash.
	intentHash, ok := common.FindDataPart("oneid.intent_mandate_hash", dataParts)
	if !ok {
		updater.Failed("Missing oneid.intent_mandate_hash")
		return fmt.Errorf("missing oneid.intent_mandate_hash")
	}

	// Extract the user's email for identity binding.
	userEmail, ok := common.FindDataPart("user_email", dataParts)
	if !ok {
		updater.Failed("Missing user_email")
		return fmt.Errorf("missing user_email")
	}

	log.Printf("Issuing SD-JWT-VC for user %v binding intent hash=%v", userEmail, intentHash)

	// Build the simulated SD-JWT-VC.
	now := time.Now().Unix()
	vc := sdJWTVC{
		Type:          "sd-jwt-vc",
		Issuer:        "https://oneid.uk",
		VerifiedEmail: fmt.Sprintf("%v", userEmail),
		TransactionData: []string{
			fmt.Sprintf("%v", intentHash),
		},
		IssuedAt:  now,
		ExpiresAt: now + 3600,
	}

	vcJSON, err := json.Marshal(vc)
	if err != nil {
		updater.Failed(fmt.Sprintf("Failed to marshal VC: %v", err))
		return err
	}

	// Base64url-encode the JSON payload to produce the user_authorization string.
	userAuthorization := base64.RawURLEncoding.EncodeToString(vcJSON)

	updater.AddArtifact([]common.Part{
		{
			Kind: "data",
			Data: map[string]interface{}{
				UserAuthorizationDataKey: userAuthorization,
			},
		},
	})

	updater.Complete()
	log.Printf("SD-JWT-VC issued successfully for user %v (intent)", userEmail)
	return nil
}
