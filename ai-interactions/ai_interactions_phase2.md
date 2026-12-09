# Interactions of the AI-aided pair with LLMs in Phase 2

**AI-aided pair in Phase 2:**

- Enkhdalai Munkhdorj (k12542259)
- Karin Wagner (k09825340)

---

This file gives an overview of our interactions with LLMs. German prompts are translated into English, and some prompts are shortened (…). We do not list the entire conversation, which consists of several chats by the two team members with different chatbots.

Not included is a first attempt with Mistral. It answered the hypotheses fully, but we did not use it for the presentation because we continued with Claude and other chatbots. When we started the chats for Phase 2, we let Claude create a knowledge base with the framework conditions and the hypotheses agreed on with the non-AI-aided pair.

---

## General

Examples:

- “The doc file describes our task and contains the requirements. Further framework conditions are in the PDF. The other files are results from Phase 1. How would you approach Phase 2? (I am now in the AI-aided team.)”
- “This exercise is about visualization. Key figures are good, but only if you can see them directly in the graphics or animations. It should show how YOLO works and how it makes decisions (e.g. showing the activations in the different layers). If you take this into account, would you write a different script?”
- “Please make me a minimal version that picks only one aspect per hypothesis (A, B, C) and shows it in one graphic. Place the scripts one level below the input data. You can also tell me which views I should take from the HTML because they are meaningful!”
- “We have now focused strongly on our hypotheses. What else would you highlight as remarkable about opening the black box of YOLO?”
- “With which text and which visualization can we address this hypothesis specifically?”
- “Please revise phase2_yolo_explorer.py so that it contains only English terms. In ‘Why does the object light up’, the relevant backbone positions should also be marked with dashed lines!”

## Reporting bugs and testing

Examples:

- “I think the heatmap in view 1 is not working. The first image in this view is just the original image.”
- “If you move the layer slider manually, it works great, but with the play button it doesn’t.”
- “Should view 2 look like this?” (with screenshots)
- “Isn’t the y-axis label a bit imprecise?”

## Critique and checking

Examples:

- “Can we confirm this?: Missed detections and low confidence on small PASCAL VOC objects occur because high-resolution spatial features attenuate in deeper layers.”
- “What are the weaknesses of the AI-aided results?”
- “Here are the results of the other team. Please explain them to me and give me your opinion!”

## Other frequent interactions

Several kinds of interactions with the LLM were used frequently but are not listed here in detail:

- The LLM suggested how to continue, and we agreed.
- We selected a phrase in the answer and asked for an explanation or details.
- We inserted error messages and asked for a fix, help or advice.
- We asked for an update or simply for a translation.
- We asked for time estimates (time to finish something or to read a certain text).
- We asked to improve something (larger font, size of figures, …).
- We asked for advice on slides and phrasing.
- We asked to turn content into specific file types (MD, PDF, …).
- We asked for suggestions on which objects to look at in our explorer app.
