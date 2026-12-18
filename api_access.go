package kvm

import (
	"context"
	"crypto/rand"
	"crypto/sha256"
	"crypto/subtle"
	"encoding/hex"
	"errors"
	"fmt"
	"net/http"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/jetkvm/kvm/internal/hidrpc"
)

type APIRole string

const (
	APIRoleView    APIRole = "view"
	APIRoleControl APIRole = "control"
	APIRoleAdmin   APIRole = "admin"
	APIRoleWebUI   APIRole = "webui"
)

var apiRoleRank = map[APIRole]int{APIRoleView: 1, APIRoleControl: 2, APIRoleAdmin: 3}

func (r APIRole) allows(need APIRole) bool {
	return apiRoleRank[need] > 0 && apiRoleRank[r] >= apiRoleRank[need]
}

func (h RPCHandler) role() APIRole {
	if h.Role == "" {
		return APIRoleAdmin
	}
	return h.Role
}

type APIToken struct {
	ID         string     `json:"id"`
	Name       string     `json:"name"`
	Role       APIRole    `json:"role"`
	Client     string     `json:"client"`
	Hash       string     `json:"hash"`
	LastUsedAt *time.Time `json:"last_used_at,omitempty"`
	ExpiresAt  *time.Time `json:"expires_at,omitempty"`

	// Rotation. A token that a person created with rotation allowed can
	// replace its own secret (see rpcRotateAPIToken). Rotation never changes
	// the ID, the name, or the role.
	Rotatable bool `json:"rotatable,omitempty"`
	// ChainEndsAt is the absolute end of the token, fixed when the person
	// creates it. Rotation never moves it.
	ChainEndsAt *time.Time `json:"chain_ends_at,omitempty"`
	// ExpiryDays is the lifetime that each rotation gives the token, capped at
	// ChainEndsAt. 0 means the token lasts until ChainEndsAt.
	ExpiryDays int `json:"expiry_days,omitempty"`
	// PendingHash is the successor secret. Both secrets work until the
	// successor is used once; then the successor becomes the current secret.
	PendingHash      string     `json:"pending_hash,omitempty"`
	PendingAt        *time.Time `json:"pending_at,omitempty"`
	PendingExpiresAt *time.Time `json:"pending_expires_at,omitempty"`
	// PreviousHash is the retired secret. If it shows up after the overlap,
	// someone other than the owner holds it, and the token is revoked.
	PreviousHash string     `json:"previous_hash,omitempty"`
	PromotedAt   *time.Time `json:"promoted_at,omitempty"`

	// slot is the secret that this request used. It is never stored.
	slot apiSecretSlot
}

type apiSecretSlot int

const (
	apiSlotCurrent apiSecretSlot = iota
	apiSlotPending
	apiSlotPrevious
)

type APIAccessConfig struct {
	Enabled bool       `json:"enabled"`
	Tokens  []APIToken `json:"tokens"`
}

type APITokenInfo struct {
	ID         string     `json:"id"`
	Name       string     `json:"name"`
	Role       APIRole    `json:"role"`
	Client     string     `json:"client"`
	LastUsedAt *time.Time `json:"lastUsedAt"`
	ExpiresAt  *time.Time `json:"expiresAt"`

	Rotatable       bool       `json:"rotatable"`
	RotationPending bool       `json:"rotationPending"`
	ChainEndsAt     *time.Time `json:"chainEndsAt,omitempty"`
	RotatedAt       *time.Time `json:"rotatedAt,omitempty"`
}

type APIAccessState struct {
	Enabled       bool           `json:"enabled"`
	PersonControl bool           `json:"personControl"`
	Tokens        []APITokenInfo `json:"tokens"`
}

type APITokenCreated struct {
	ID    string `json:"id"`
	Token string `json:"token"`
}

// APITokenRotated is what rotateApiToken returns. The new secret is shown one
// time only, like the secret of a new token.
type APITokenRotated struct {
	ID          string     `json:"id"`
	Token       string     `json:"token"`
	ExpiresAt   *time.Time `json:"expiresAt,omitempty"`
	ChainEndsAt *time.Time `json:"chainEndsAt,omitempty"`
}

type APIPointer struct {
	X float64 `json:"x"`
	Y float64 `json:"y"`
}

type APIActivity struct {
	Token    string      `json:"token"`
	Client   string      `json:"client"`
	Action   string      `json:"action"`
	Pointer  *APIPointer `json:"pointer,omitempty"`
	Click    bool        `json:"click,omitempty"`
	DragFrom *APIPointer `json:"dragFrom,omitempty"`
}

const (
	apiTokenPrefix           = "jk_"
	apiTokenNameMaxLength    = 64
	apiLastUsedSaveInterval  = time.Hour
	apiHumanInputHold        = 5 * time.Second
	apiTokenMaxExpiryDays    = 3650
	apiTokenDefaultChainDays = 365
	// A new secret that nobody uses within this time is dropped. The current
	// secret keeps working, so a caller that lost the new secret asks again.
	apiRotationPendingTTL = 24 * time.Hour
	// After the new secret is first used, the old one still works for this
	// long, so requests that were already in flight do not fail.
	apiRotationOverlap      = 30 * time.Second
	apiPointerEventInterval = 50 * time.Millisecond
	apiAbsMouseMax          = 32767

	apiErrUnauthorized = -32001
	apiErrForbidden    = -32002
	apiErrDisabled     = -32004
	apiErrHumanInput   = -32005
)

type apiError struct {
	Status  int
	Code    int
	Message string
	Data    string
}

func (e *apiError) Error() string { return e.Message }

var (
	apiAccessMu     sync.Mutex
	apiLastUsed     = map[string]time.Time{}
	lastHumanInput  atomic.Pointer[time.Time]
	lastAPIPointer  atomic.Pointer[time.Time]
	personControlBy atomic.Pointer[Session]
	apiSaveConfig   = SaveConfig
	apiNow          = time.Now
)

func personHasControl() bool {
	holder := personControlBy.Load()
	return holder != nil && holder.acceptsInput()
}

func rpcSetPersonControl(session *Session, held bool) error {
	sessionSwitchMu.Lock()
	defer sessionSwitchMu.Unlock()
	if session == nil || session != currentSession || !session.acceptsInput() {
		return context.Canceled
	}
	if held {
		personControlBy.Store(session)
	} else {
		personControlBy.Store(nil)
	}
	apiLogger.Info().Bool("held", held).Msg("person control changed")
	announceAPIAccessState()
	return nil
}

func releasePersonControl(session *Session) {
	personControlBy.CompareAndSwap(session, nil)
}

func recordHumanInput() {
	now := apiNow()
	lastHumanInput.Store(&now)
}

func recordHumanMouseMove() {
	if last := lastHumanInput.Load(); last != nil && apiNow().Sub(*last) < apiHumanInputHold {
		recordHumanInput()
	}
}

func recordHumanMouseReport(buttons uint8) {
	if buttons != 0 {
		recordHumanInput()
		return
	}
	recordHumanMouseMove()
}

func rpcIsMouseMove(method string, params map[string]any) bool {
	if method != "absMouseReport" && method != "relMouseReport" {
		return false
	}
	buttons, _ := params["buttons"].(float64)
	return buttons == 0
}

func reportAPIActivity(token *APIToken, action string, pointer *APIPointer, click bool) {
	sendAPIActivity(APIActivity{Token: token.Name, Client: token.Client, Action: action, Pointer: pointer, Click: click})
}

func reportAPIDrag(token *APIToken, action string, from, to *APIPointer) {
	sendAPIActivity(APIActivity{Token: token.Name, Client: token.Client, Action: action, Pointer: to, Click: true, DragFrom: from})
}

func sendAPIActivity(activity APIActivity) {
	session := currentSession
	if session == nil {
		return
	}
	if activity.Pointer != nil && !activity.Click {
		now := time.Now()
		if last := lastAPIPointer.Load(); last != nil && now.Sub(*last) < apiPointerEventInterval {
			return
		}
		lastAPIPointer.Store(&now)
	}
	writeJSONRPCEvent("apiActivity", activity, session)
}

func apiInputActivity(method string, params map[string]any) (string, *APIPointer, bool) {
	switch method {
	case "absMouseReport":
		x, _ := params["x"].(float64)
		y, _ := params["y"].(float64)
		buttons, _ := params["buttons"].(float64)
		pointer := &APIPointer{X: x / apiAbsMouseMax, Y: y / apiAbsMouseMax}
		if buttons != 0 {
			return "Pressed a mouse button", pointer, true
		}
		return "Moved the pointer", pointer, false
	case "relMouseReport":
		return "Moved the mouse", nil, false
	case "wheelReport":
		return "Scrolled", nil, false
	default:
		return "Pressed keys", nil, false
	}
}

func announceAPIAccessState() {
	writeJSONRPCEvent("apiAccessState", map[string]bool{"enabled": config.APIAccess.Enabled, "personControl": personHasControl()}, currentSession)
}

func hashAPIToken(token string) string {
	sum := sha256.Sum256([]byte(token))
	return hex.EncodeToString(sum[:])
}

func randomHex(bytes int) (string, error) {
	buf := make([]byte, bytes)
	if _, err := rand.Read(buf); err != nil {
		return "", err
	}
	return hex.EncodeToString(buf), nil
}

func replaceAPITokens(mutate func(tokens []APIToken) []APIToken) error {
	previous := config.APIAccess.Tokens
	next := mutate(append([]APIToken(nil), previous...))
	config.APIAccess.Tokens = next
	if err := apiSaveConfig(); err != nil {
		config.APIAccess.Tokens = previous
		return fmt.Errorf("failed to save API tokens: %w", err)
	}
	return nil
}

func rpcGetAPIAccess() APIAccessState {
	ensureConfigLoaded()
	apiAccessMu.Lock()
	defer apiAccessMu.Unlock()

	state := APIAccessState{
		Enabled:       config.APIAccess.Enabled,
		PersonControl: personHasControl(),
		Tokens:        make([]APITokenInfo, 0, len(config.APIAccess.Tokens)),
	}
	for _, token := range config.APIAccess.Tokens {
		info := APITokenInfo{
			ID:         token.ID,
			Name:       token.Name,
			Role:       token.Role,
			Client:     token.Client,
			LastUsedAt: token.LastUsedAt,
			ExpiresAt:  token.ExpiresAt,

			Rotatable:       token.Rotatable,
			RotationPending: token.PendingHash != "",
			ChainEndsAt:     token.ChainEndsAt,
			RotatedAt:       token.PromotedAt,
		}
		if used, ok := apiLastUsed[token.ID]; ok {
			info.LastUsedAt = &used
		}
		state.Tokens = append(state.Tokens, info)
	}
	return state
}

func rpcSetAPIAccessEnabled(enabled bool) error {
	ensureConfigLoaded()
	apiAccessMu.Lock()
	defer apiAccessMu.Unlock()

	previous := config.APIAccess.Enabled
	config.APIAccess.Enabled = enabled
	if err := apiSaveConfig(); err != nil {
		config.APIAccess.Enabled = previous
		return fmt.Errorf("failed to save API access state: %w", err)
	}
	apiLogger.Info().Bool("enabled", enabled).Msg("API access changed")
	announceAPIAccessState()
	return nil
}

func rpcCreateAPIToken(name string, role string, client string, expiresInDays int, rotatable bool, maxChainDays int) (*APITokenCreated, error) {
	ensureConfigLoaded()
	name = strings.TrimSpace(name)
	if name == "" || len(name) > apiTokenNameMaxLength {
		return nil, fmt.Errorf("the token name must have 1 to %d characters", apiTokenNameMaxLength)
	}
	if apiRoleRank[APIRole(role)] == 0 {
		return nil, fmt.Errorf("unknown role: %s", role)
	}
	if len(client) > apiTokenNameMaxLength {
		return nil, errors.New("the client name is too long")
	}
	if expiresInDays < 0 || expiresInDays > apiTokenMaxExpiryDays {
		return nil, fmt.Errorf("expiresInDays must be 0 to %d", apiTokenMaxExpiryDays)
	}
	if !rotatable && maxChainDays != 0 {
		return nil, errors.New("maxChainDays needs rotatable")
	}
	if rotatable && maxChainDays == 0 {
		maxChainDays = apiTokenDefaultChainDays
	}
	if maxChainDays < 0 || maxChainDays > apiTokenMaxExpiryDays {
		return nil, fmt.Errorf("maxChainDays must be 1 to %d", apiTokenMaxExpiryDays)
	}

	id, err := randomHex(8)
	if err != nil {
		return nil, err
	}
	secret, err := randomHex(24)
	if err != nil {
		return nil, err
	}
	secret = apiTokenPrefix + secret

	now := apiNow().UTC()
	token := APIToken{
		ID:     id,
		Name:   name,
		Role:   APIRole(role),
		Client: client,
		Hash:   hashAPIToken(secret),
	}
	if expiresInDays > 0 {
		expires := now.Add(time.Duration(expiresInDays) * 24 * time.Hour)
		token.ExpiresAt = &expires
	}
	if rotatable {
		chainEnd := now.Add(time.Duration(maxChainDays) * 24 * time.Hour)
		token.Rotatable = true
		token.ChainEndsAt = &chainEnd
		token.ExpiryDays = expiresInDays
		if token.ExpiresAt == nil || token.ExpiresAt.After(chainEnd) {
			token.ExpiresAt = &chainEnd
		}
	}

	apiAccessMu.Lock()
	defer apiAccessMu.Unlock()
	if err := replaceAPITokens(func(tokens []APIToken) []APIToken { return append(tokens, token) }); err != nil {
		return nil, err
	}
	apiLogger.Info().Str("token", name).Str("role", role).Bool("rotatable", rotatable).Msg("API token created")
	return &APITokenCreated{ID: id, Token: secret}, nil
}

func rpcRevokeAPIToken(id string) error {
	ensureConfigLoaded()
	apiAccessMu.Lock()
	defer apiAccessMu.Unlock()

	found := false
	err := replaceAPITokens(func(tokens []APIToken) []APIToken {
		kept := tokens[:0]
		for _, token := range tokens {
			if token.ID == id {
				found = true
				apiLogger.Info().Str("token", token.Name).Msg("API token revoked")
				continue
			}
			kept = append(kept, token)
		}
		return kept
	})
	if err != nil {
		return err
	}
	if !found {
		return fmt.Errorf("unknown token: %s", id)
	}
	delete(apiLastUsed, id)
	return nil
}

// revokeAPITokenLocked removes a token. The caller holds apiAccessMu.
func revokeAPITokenLocked(id string) {
	if err := replaceAPITokens(func(tokens []APIToken) []APIToken {
		kept := tokens[:0]
		for _, token := range tokens {
			if token.ID != id {
				kept = append(kept, token)
			}
		}
		return kept
	}); err != nil {
		apiLogger.Error().Err(err).Msg("failed to save the revocation of an API token")
		return
	}
	delete(apiLastUsed, id)
}

// rpcRotateAPIToken lets a token replace its own secret, with the pattern of
// refresh token rotation (RFC 9700, section 4.14): it returns a new secret,
// the old secret keeps working until the new one is used once, and a retired
// secret that is used after that revokes the token. It follows the guidance of
// RFC 6819 (limit the lifetime of credentials) in that a person fixes the end
// of the token when they create it, and no rotation moves that end.
//
// Only a token that a person created with rotation allowed can do this, and
// only for itself, so a rotation can never raise a role or touch another token.
func rpcRotateAPIToken(_ *Session, token *APIToken) (*APITokenRotated, error) {
	if token == nil {
		return nil, errors.New("only an API token can rotate itself; in the web UI, create a new token instead")
	}
	ensureConfigLoaded()
	apiAccessMu.Lock()
	defer apiAccessMu.Unlock()

	if token.slot == apiSlotPrevious {
		return nil, errors.New("this secret was already replaced; use the new secret")
	}
	index := slices.IndexFunc(config.APIAccess.Tokens, func(stored APIToken) bool { return stored.ID == token.ID })
	if index < 0 {
		return nil, apiRevokedError()
	}
	stored := config.APIAccess.Tokens[index]
	if !stored.Rotatable || stored.ChainEndsAt == nil {
		return nil, errors.New("this token was not created with rotation allowed; a person can create a token with rotation in the JetKVM settings")
	}

	now := apiNow().UTC()
	if !now.Before(*stored.ChainEndsAt) {
		return nil, fmt.Errorf("this token reached its final end on %s; a person must create a new token", stored.ChainEndsAt.UTC().Format(time.DateOnly))
	}
	expires := *stored.ChainEndsAt
	if stored.ExpiryDays > 0 {
		if renewed := now.Add(time.Duration(stored.ExpiryDays) * 24 * time.Hour); renewed.Before(expires) {
			expires = renewed
		}
	}

	secret, err := randomHex(24)
	if err != nil {
		return nil, err
	}
	secret = apiTokenPrefix + secret
	hash := hashAPIToken(secret)
	if err := replaceAPITokens(func(tokens []APIToken) []APIToken {
		tokens[index].PendingHash = hash
		tokens[index].PendingAt = &now
		tokens[index].PendingExpiresAt = &expires
		return tokens
	}); err != nil {
		return nil, err
	}
	apiLogger.Info().Str("token", stored.Name).Msg("API token rotation started")
	return &APITokenRotated{ID: stored.ID, Token: secret, ExpiresAt: &expires, ChainEndsAt: stored.ChainEndsAt}, nil
}

func authenticateAPIToken(authorization string) (*APIToken, *apiError) {
	ensureConfigLoaded()
	apiAccessMu.Lock()
	defer apiAccessMu.Unlock()

	if !config.APIAccess.Enabled {
		return nil, apiDisabledError()
	}

	scheme, secret, ok := strings.Cut(authorization, " ")
	if !ok || !strings.EqualFold(scheme, "Bearer") || strings.TrimSpace(secret) == "" {
		return nil, &apiError{Status: http.StatusUnauthorized, Code: apiErrUnauthorized, Message: "Send the token in the header: Authorization: Bearer <token>"}
	}

	hash := []byte(hashAPIToken(strings.TrimSpace(secret)))
	var match *APIToken
	for i := range config.APIAccess.Tokens {
		stored := &config.APIAccess.Tokens[i]
		for slot, candidate := range map[apiSecretSlot]string{apiSlotCurrent: stored.Hash, apiSlotPending: stored.PendingHash, apiSlotPrevious: stored.PreviousHash} {
			if candidate != "" && subtle.ConstantTimeCompare(hash, []byte(candidate)) == 1 {
				token := *stored
				token.slot = slot
				match = &token
			}
		}
	}
	if match == nil {
		return nil, apiRevokedError()
	}

	now := apiNow()
	switch match.slot {
	case apiSlotPending:
		if match.PendingAt == nil || now.Sub(*match.PendingAt) > apiRotationPendingTTL {
			return nil, apiRevokedError()
		}
		// The new secret is judged by the expiry that rotation gave it.
		match.ExpiresAt = match.PendingExpiresAt
	case apiSlotPrevious:
		if match.PromotedAt != nil && now.Sub(*match.PromotedAt) <= apiRotationOverlap {
			match.slot = apiSlotPrevious
			break
		}
		// A retired secret came back after the overlap. The owner has the new
		// secret, so another party has this one: end the whole token.
		revokeAPITokenLocked(match.ID)
		apiLogger.Warn().Str("token", match.Name).Msg("a retired API token secret was used again; the token was revoked")
		return nil, &apiError{Status: http.StatusUnauthorized, Code: apiErrUnauthorized, Message: fmt.Sprintf("A retired secret of the token %q was used again, so the token was revoked. A person must create a new token in the JetKVM settings.", match.Name)}
	}
	if apiErr := apiExpiredError(match, now); apiErr != nil {
		return nil, apiErr
	}

	if match.slot == apiSlotPending {
		promoted := now.UTC()
		if err := replaceAPITokens(func(tokens []APIToken) []APIToken {
			for i := range tokens {
				if tokens[i].ID != match.ID {
					continue
				}
				tokens[i].PreviousHash = tokens[i].Hash
				tokens[i].Hash = tokens[i].PendingHash
				tokens[i].ExpiresAt = tokens[i].PendingExpiresAt
				tokens[i].PendingHash, tokens[i].PendingAt, tokens[i].PendingExpiresAt = "", nil, nil
				tokens[i].PromotedAt = &promoted
			}
			return tokens
		}); err != nil {
			// The new secret keeps working as a pending secret; the next call
			// tries to save the switch again.
			apiLogger.Warn().Err(err).Msg("failed to save the rotation of an API token")
		} else {
			apiLogger.Info().Str("token", match.Name).Msg("API token rotated")
		}
		match.slot = apiSlotCurrent
	}

	apiLastUsed[match.ID] = now
	if match.LastUsedAt == nil || now.Sub(*match.LastUsedAt) >= apiLastUsedSaveInterval {
		used := now.UTC()
		if err := replaceAPITokens(func(tokens []APIToken) []APIToken {
			for i := range tokens {
				if tokens[i].ID == match.ID {
					tokens[i].LastUsedAt = &used
				}
			}
			return tokens
		}); err != nil {
			apiLogger.Warn().Err(err).Msg("failed to save the last use of an API token")
		}
	}
	return match, nil
}

func apiDisabledError() *apiError {
	return &apiError{Status: http.StatusForbidden, Code: apiErrDisabled, Message: "API access is off. A person must turn it on in the JetKVM settings."}
}

func apiRevokedError() *apiError {
	return &apiError{Status: http.StatusUnauthorized, Code: apiErrUnauthorized, Message: "The token is not valid. It was revoked or it never existed."}
}

func apiExpiredError(token *APIToken, now time.Time) *apiError {
	if token.ExpiresAt == nil || now.Before(*token.ExpiresAt) {
		return nil
	}
	return &apiError{Status: http.StatusUnauthorized, Code: apiErrUnauthorized, Message: fmt.Sprintf("The token %q expired on %s. A person must create a new token in the JetKVM settings.", token.Name, token.ExpiresAt.UTC().Format(time.DateOnly))}
}

func apiAccessError(token *APIToken) *apiError {
	apiAccessMu.Lock()
	defer apiAccessMu.Unlock()
	if !config.APIAccess.Enabled {
		return apiDisabledError()
	}
	index := slices.IndexFunc(config.APIAccess.Tokens, func(t APIToken) bool { return t.ID == token.ID })
	if index < 0 {
		return apiRevokedError()
	}
	return apiExpiredError(&config.APIAccess.Tokens[index], apiNow())
}

func apiPersonControlError() *apiError {
	if !personHasControl() {
		return nil
	}
	return &apiError{Status: http.StatusConflict, Code: apiErrHumanInput, Message: "A person has control of the keyboard and mouse. Wait and try again. Calls work again after that person selects Resume."}
}

func apiInputError(token *APIToken) *apiError {
	if apiErr := apiAccessError(token); apiErr != nil {
		return apiErr
	}
	if apiErr := apiPersonControlError(); apiErr != nil {
		return apiErr
	}
	if last := lastHumanInput.Load(); last != nil && apiNow().Sub(*last) < apiHumanInputHold {
		return &apiError{Status: http.StatusConflict, Code: apiErrHumanInput, Message: "A person is using the keyboard or mouse. Wait 5 seconds and try again."}
	}
	return nil
}

func executeTokenKeyboardMacro(token *APIToken, macro []hidrpc.KeyboardMacroStep) error {
	run := tryRegisterKeyboardMacro()
	if run == nil {
		return &apiError{Status: http.StatusConflict, Code: apiErrHumanInput, Message: "The keyboard is in use. Wait a few seconds and try again."}
	}
	run.allowed = func() error {
		if apiErr := apiInputError(token); apiErr != nil {
			return apiErr
		}
		return nil
	}
	return run.execute(nil, macro)
}

func callAPIMethod(token *APIToken, method string, params map[string]any) (any, *apiError) {
	handler, ok := rpcHandlers[method]
	if !ok {
		return nil, &apiError{Status: http.StatusOK, Code: -32601, Message: "Method not found"}
	}
	if need := handler.role(); !token.Role.allows(need) {
		if need == APIRoleWebUI {
			return nil, &apiError{Status: http.StatusForbidden, Code: apiErrForbidden, Message: fmt.Sprintf("The method %s works only in the JetKVM web UI.", method)}
		}
		return nil, &apiError{Status: http.StatusForbidden, Code: apiErrForbidden, Message: fmt.Sprintf("The method %s needs the %s role. The token %q has the %s role.", method, need, token.Name, token.Role)}
	}
	if handler.Input {
		if apiErr := apiInputError(token); apiErr != nil {
			return nil, apiErr
		}
	}

	scopedLogger := apiLogger.With().Str("token", token.Name).Str("method", method).Logger()
	result, err := callRPCHandler(scopedLogger, handler, params, nil, token)
	if err != nil {
		scopedLogger.Warn().Err(err).Msg("API call failed")
		var apiErr *apiError
		if errors.As(err, &apiErr) {
			return nil, apiErr
		}
		return nil, &apiError{Status: http.StatusOK, Code: -32603, Message: "Internal error", Data: err.Error()}
	}
	scopedLogger.Debug().Msg("API call")
	if handler.Input {
		action, pointer, click := apiInputActivity(method, params)
		reportAPIActivity(token, action, pointer, click)
	}
	return result, nil
}
