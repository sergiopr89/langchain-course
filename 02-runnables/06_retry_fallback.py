from langchain_core.runnables import RunnableLambda
from langchain_core.runnables import RunnableConfig


# --------------------------------------------------
# 1. RunnableRetry
# --------------------------------------------------

attempts = 0

def unstable_operation(data: dict) -> str:
    global attempts
    attempts += 1

    print(f"Attempt {attempts}")

    if attempts < 3:
        raise ConnectionError("Temporary API failure")

    return f"Successfully processed: {data['message']}"


retry_chain = RunnableLambda(unstable_operation).with_retry(
    retry_if_exception_type=(ConnectionError,),
    stop_after_attempt=3,
    wait_exponential_jitter=False,
)

print("\n--- RETRY ---")
result = retry_chain.invoke({
    "message": "Hello LangChain"
})

print(result)


# --------------------------------------------------
# 2. RunnableWithFallbacks
# --------------------------------------------------

def primary_service(data: dict) -> str:
    raise ConnectionError("Primary service unavailable")


def fallback_service(data: dict) -> str:
    return f"Fallback processed: {data['message']}"


primary = RunnableLambda(primary_service)
fallback = RunnableLambda(fallback_service)

fallback_chain = primary.with_fallbacks(
    [fallback],
    exceptions_to_handle=(ConnectionError,),
)

print("\n--- FALLBACK ---")
result = fallback_chain.invoke({
    "message": "Hello LangChain"
})

print(result)


# --------------------------------------------------
# 3. RunnableConfig
# --------------------------------------------------

def process(data: dict) -> str:
    return f"Processing: {data['message']}"


chain = RunnableLambda(process)

print("\n--- CONFIG ---")

result = chain.invoke(
    {"message": "Hello LangChain"},
    config=RunnableConfig(
        run_name="dummy-processing",
        tags=["learning", "runnables"],
        metadata={
            "environment": "development",
            "version": "1.0",
        },
    ),
)

print(result)
