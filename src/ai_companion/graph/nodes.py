import os
from uuid import uuid4

from langchain_core.messages import AIMessage, HumanMessage, RemoveMessage
from langchain_core.runnables import RunnableConfig

from ai_companion.graph.state import AICompanionState
from ai_companion.graph.utils.chains import (
    get_character_response_chain,
    get_router_chain,
)
from ai_companion.graph.utils.helpers import (
    get_chat_model,
    get_text_to_image_module,
    get_text_to_speech_module,
)
from ai_companion.modules.memory.long_term.memory_manager import get_memory_manager
from ai_companion.modules.schedules.context_generation import ScheduleContextGenerator
from ai_companion.settings import settings


async def router_node(state: AICompanionState):
    # Get the router chain responsible for deciding which workflow/agent to trigger
    chain = get_router_chain()
    # Call the router chain asynchronously.
    # We pass only the most recent N messages (defined by ROUTER_MESSAGES_TO_ANALYZE)
    # so the router analyzes the latest context instead of the entire conversation history.
    response = await chain.ainvoke({"messages": state["messages"][-settings.ROUTER_MESSAGES_TO_ANALYZE :]})
    # The router chain returns a response object with a 'response_type',
    # which tells the LangGraph which workflow to follow next.
    # We store this value in the state under the key 'workflow'.
    return {"workflow": response.response_type}


def context_injection_node(state: AICompanionState):
    # Get the current activity from the schedule context generator
    schedule_context = ScheduleContextGenerator.get_current_activity()

    # Fetch the previously stored activity from state
    # If it does not exist, default to an empty string
    previous_activity = state.get("current_activity", "")

    # Determine whether the activity has changed since the last run.
    if schedule_context != previous_activity:
        apply_activity = True
    else:
        apply_activity = False
    return {"apply_activity": apply_activity, "current_activity": schedule_context}


async def conversation_node(state: AICompanionState, config: RunnableConfig):
    # Get the ava's current activity
    current_activity = ScheduleContextGenerator.get_current_activity()
    # Retrieve previously stored memory context from the LangGraph state.
    memory_context = state.get("memory_context", "")
    # Retrieve the ava's persona response chain.
    chain = get_character_response_chain(state.get("summary", ""))

    # Invoke the character response chain asynchronously.
    # By Passing:
    #   - all messages in the conversation so far
    #   - the user's current activity
    #   - memory context (long-term extracted memories)
    response = await chain.ainvoke(
        {
            "messages": state["messages"],
            "current_activity": current_activity,
            "memory_context": memory_context,
        },
        config,
    )
    # Append the model’s response as an AIMessage so it becomes part of the conversation history in LangGraph state.
    return {"messages": AIMessage(content=response)}


async def image_node(state: AICompanionState, config: RunnableConfig):
    current_activity = ScheduleContextGenerator.get_current_activity()
    memory_context = state.get("memory_context", "")

    chain = get_character_response_chain(state.get("summary", ""))
    text_to_image_module = get_text_to_image_module()

    scenario = await text_to_image_module.create_scenario(state["messages"][-5:])
    os.makedirs("generated_images", exist_ok=True)
    img_path = f"generated_images/image_{str(uuid4())}.png"
    await text_to_image_module.generate_image(scenario.image_prompt, img_path)

    # Inject the image prompt information as an AI message
    scenario_message = HumanMessage(content=f"<image attached by Ava generated from prompt: {scenario.image_prompt}>")
    updated_messages = state["messages"] + [scenario_message]

    response = await chain.ainvoke(
        {
            "messages": updated_messages,
            "current_activity": current_activity,
            "memory_context": memory_context,
        },
        config,
    )

    return {"messages": AIMessage(content=response), "image_path": img_path}


async def audio_node(state: AICompanionState, config: RunnableConfig):
    current_activity = ScheduleContextGenerator.get_current_activity()
    memory_context = state.get("memory_context", "")

    chain = get_character_response_chain(state.get("summary", ""))
    text_to_speech_module = get_text_to_speech_module()

    response = await chain.ainvoke(
        {
            "messages": state["messages"],
            "current_activity": current_activity,
            "memory_context": memory_context,
        },
        config,
    )
    output_audio = await text_to_speech_module.synthesize(response)

    return {"messages": response, "audio_buffer": output_audio}


async def summarize_conversation_node(state: AICompanionState):
    # Load the chat model
    model = get_chat_model()
    # Get the previously stored summary from state
    summary = state.get("summary", "")

    
    # If a previous summary exists, instruct the model to *extend* it.
    if summary:
        summary_message = (
            f"This is summary of the conversation to date between Ava and the user: {summary}\n\n"
            "Extend the summary by taking into account the new messages above:"
        )
    # If no summary exists yet, instruct the model to *create* a new summary.
    else:
        summary_message = (
            "Create a summary of the conversation above between Ava and the user. "
            "The summary must be a short description of the conversation so far, "
            "but that captures all the relevant information shared between Ava and the user:"
        )
    # Add a new HumanMessage containing the instruction (summary_message)
    # to the conversation so the model knows what to summarize.
    messages = state["messages"] + [HumanMessage(content=summary_message)]
    # Invoke the model asynchronously to generate the summary.
    response = await model.ainvoke(messages)

    # Remove older messages from the state to prevent the conversation from growing indefinitely.
    # We keep only the most recent N messages where:
    # N = settings.TOTAL_MESSAGES_AFTER_SUMMARY
    delete_messages = [RemoveMessage(id=m.id) for m in state["messages"][: -settings.TOTAL_MESSAGES_AFTER_SUMMARY]]
    
    # Return the updated summary and the list of messages to delete.
    return {"summary": response.content, "messages": delete_messages}


async def memory_extraction_node(state: AICompanionState):
    """Extract and store important information from the last message."""
    # if state["messaged"] is empty then return an empty dict.
    if not state["messages"]:
        return {}

    # Get an instance of the memory manager (responsible for storing long-term memories)
    memory_manager = get_memory_manager()
    # Extract meaningful information from the latest message and store it into long-term memory
    await memory_manager.extract_and_store_memories(state["messages"][-1])
    # Return an empty dict because this node does not modify the LangGraph state
    return {}


def memory_injection_node(state: AICompanionState):
    """Retrieve and inject relevant memories into the character card."""
    memory_manager = get_memory_manager()

    # Get relevant memories based on recent conversation
    recent_context = " ".join([m.content for m in state["messages"][-3:]])
    memories = memory_manager.get_relevant_memories(recent_context)

    # Format memories for the character card
    memory_context = memory_manager.format_memories_for_prompt(memories)

    return {"memory_context": memory_context}
