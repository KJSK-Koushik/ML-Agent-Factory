# ML Factory Chatbot Decision Assistant Report

## Why This Change Was Needed

The chatbot was technically correct but sounded like a developer tool. A client does not want to read:

```text
Estimated price: 127.67 in the same unit as the training column.
Assumptions used...
```

Clients expect a decision-ready answer:

```text
Estimated Price: Rs 1.01 Crore
Expected Range: Rs 73.86 Lakh - Rs 1.28 Crore
Confidence: Good
Signal: Good screening candidate
Insight: ...
Recommendation: ...
```

The chatbot now behaves like a model-grounded decision assistant.

## Architecture

The new design is similar to a RAG/tool-calling system:

1. User asks in natural language.
2. Chatbot extracts the business scenario.
3. Chatbot maps user words to trained-model feature names.
4. Chatbot calls the saved model artifact for prediction.
5. Chatbot retrieves artifact context: metrics, feature importances, training stats, assumptions, OOD warnings.
6. Chatbot builds a grounded decision payload.
7. If an Anthropic API key is configured, the LLM can polish the wording without adding facts.
8. If no LLM key exists, the deterministic decision formatter still returns a client-ready answer.

The LLM is not allowed to invent metrics, prices, trends, or recommendations. The trained model and artifact remain the source of truth.

## What Was Implemented

### Natural Client Input

The chatbot now understands inputs like:

```text
3 BHK, 1500 sqft in Whitefield
Location: Whitefield, Bengaluru Size: 3 BHK Sqft: 1500
income=72000, tenure=3, age=35
```

It maps client words to model fields:

| Client wording | Model field |
| --- | --- |
| Location, locality, area | location |
| Sqft, sq ft, square feet | total_sqft |
| BHK, bedrooms | size |
| bathrooms | bath |

### Client-Friendly Decision Output

For regression models, the chatbot now returns:

- Estimated value
- Expected range
- Market/data trend if supported by the artifact
- Confidence label
- Signal
- Insight
- Recommendation
- Things to verify

For classification models, it returns:

- Predicted outcome
- Confidence
- Model quality signal
- Decision recommendation
- Risk notes

### Domain-Aware Formatting

For Indian real-estate style datasets, the chatbot formats values as:

```text
Rs 1.01 Crore
Rs 73.86 Lakh
```

For other domains, it keeps generic numeric formatting so it does not force real-estate language onto churn, fraud, pricing, sales, or operational datasets.

### Safer Missing-Field Handling

If the user does not provide every training field, the chatbot fills missing values carefully:

- Numeric fields use typical training values.
- High-cardinality categoricals like `society` use a neutral unseen-category baseline, not a random top society.
- The answer summarizes that some fields were filled from defaults without dumping every internal column.

### Trend Handling

The chatbot does not hallucinate trend. If the uploaded artifact does not contain reliable time-based trend data, it says:

```text
Market/Data Trend: Not measured in the uploaded dataset
```

If we later add external APIs or time-series summaries, this slot can show live or dataset-derived trends.

## Example Verified Output

Input:

```text
Location: Whitefield, Bengaluru Size: 3 BHK Sqft: 1500 ,what is the Estimated Price?
```

Output:

```text
Estimated Price: Rs 1.01 Crore
Expected Range: Rs 73.86 Lakh - Rs 1.28 Crore
Market/Data Trend: Not measured in the uploaded dataset
Confidence: Good (R2=0.773)
Signal: Good screening candidate

Insight:
For 3 BHK, 1500 sqft, Whitefield, the model estimate can be used as a benchmark for shortlist comparison or negotiation.

Recommendation:
Good option for further investment review. Compare the seller quote against this range before negotiating.

Things to verify:
- Some missing inputs were filled from training defaults.
```

## Files Changed

- `backend/ml_factory/agents/chatbot.py`
- `frontend/src/main.jsx`
- `frontend/src/styles.css`

## LLM Integration

The backend already supports Anthropic through:

```text
ML_FACTORY_ANTHROPIC_API_KEY
ML_FACTORY_ANTHROPIC_MODEL
```

When the key is present, the LLM acts as a language layer over the grounded payload. When the key is absent, the deterministic formatter returns the same facts in a structured client-friendly format.

## What Still Needs Work

1. Add a pluggable provider interface for OpenAI, Anthropic, local Ollama, or other LLM providers.
2. Store full training-data summaries so the chatbot can answer dataset questions like average price in Whitefield from aggregates.
3. Add optional external APIs for market comparables, clearly labeled as external data.
4. Add calibrated prediction intervals instead of using MAE-based ranges.
5. Add a schema-aware form so clients can fill required model fields without guessing names.

