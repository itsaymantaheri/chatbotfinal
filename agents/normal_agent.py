import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from openai import AzureOpenAI
from config.settings import (
    AZURE_OPENAI_API_KEY,
    AZURE_OPENAI_ENDPOINT,
    AZURE_OPENAI_API_VERSION,
    AZURE_OPENAI_DEPLOYMENT,
    SYSTEM_PROMPTS,
    AGENT_TEMPERATURE,
    AGENT_MAX_COMPLETION_TOKENS
)


class NormalAgent:
    """
    General-purpose conversational agent for the STATOUR platform.
    Uses Azure OpenAI Service.
    """

    def __init__(self):
        self.client = AzureOpenAI(
            api_key=AZURE_OPENAI_API_KEY,
            azure_endpoint=AZURE_OPENAI_ENDPOINT,
            api_version=AZURE_OPENAI_API_VERSION
        )
        self.deployment = AZURE_OPENAI_DEPLOYMENT
        self.system_prompt = SYSTEM_PROMPTS["normal"]
        self.conversation_history = []
        self.agent_name = "Assistant Général STATOUR"

        # Initialize with system prompt
        self.conversation_history.append({
            "role": "system",
            "content": self.system_prompt
        })

    def chat(self, user_message: str) -> str:
        """
        Send a message and get a response.
        """
        self.conversation_history.append({
            "role": "user",
            "content": user_message
        })

        try:
            response = self.client.chat.completions.create(
                model=self.deployment,
                messages=self.conversation_history,
                temperature=AGENT_TEMPERATURE,
                max_completion_tokens=AGENT_MAX_COMPLETION_TOKENS
            )

            assistant_message = response.choices[0].message.content

            self.conversation_history.append({
                "role": "assistant",
                "content": assistant_message
            })

            return assistant_message

        except Exception as e:
            error_msg = f"❌ Error: {str(e)}"
            return error_msg

    def reset_conversation(self):
        """Reset conversation history."""
        self.conversation_history = [{
            "role": "system",
            "content": self.system_prompt
        }]
        return "🔄 Conversation reset."

    def get_conversation_length(self) -> int:
        return len(self.conversation_history) - 1


def main():
    print("=" * 60)
    print("🏛️  STATOUR - Assistant Général")
    print("   Ministère du Tourisme du Maroc")
    print("=" * 60)
    print("Commands:  /reset  /quit")
    print("=" * 60)
    print()

    agent = NormalAgent()

    welcome = agent.chat("Présente-toi brièvement et dis bonjour à l'utilisateur.")
    print(f"🤖 {agent.agent_name}:\n{welcome}\n")

    while True:
        try:
            user_input = input("👤 Vous: ").strip()

            if not user_input:
                continue

            if user_input.lower() == "/quit":
                print("\n👋 Au revoir!")
                break

            if user_input.lower() == "/reset":
                print(f"\n{agent.reset_conversation()}\n")
                continue

            response = agent.chat(user_input)
            print(f"\n🤖 {agent.agent_name}:\n{response}\n")

        except KeyboardInterrupt:
            print("\n\n👋 Au revoir!")
            break


if __name__ == "__main__":
    main()