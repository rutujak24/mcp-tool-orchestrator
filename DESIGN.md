# DESIGN.md

Loom video link: https://www.loom.com/share/b7653cfd488342f89c15e0723eaef364


## Implementation details

This project wraps a FastAPI server with 191 mock tools across 7 services: Gmail, Google Calendar, Google Drive, Slack, Linear, GitHub and Perplexity.

My goal was to implement POST /chat so that it could take any user message, pick the appropriate tools, run them in the correct order and return the final reply as well as the full tool_calls log. Every actual tool call appears in tool_calls so execution is easy to inspect and test.

I focused on two main things:

- Tool routing: for sending all 191 tool schemas to the LLM on every call is slow, expensive and reduces accuracy.

- Orchestration: loop quality (so the agent can do multi-step work across services, recover from tool errors, ask when the prompt is ambiguous and not just pretend to have succeeded when something is missing).

I kept it as simple and didn't add any extra packages beyond what was already in the pyproject.toml. I didn't make any changes to main.py, chat_schema.py or any of the mock service files. All my code is in three files:

- backend/solution.py will deal with the POST /chat endpoint and will call run_chat.
- backend/helpers/router.py will build the keyword index across the 191 tools and will select which tools to load.
- backend/helpers/agent.py will deal with cleaning up the tool schemas, dynamically loading the tools and running the tool calling loop.


## Tool routing

### Options I thought about for tool routing

- Sending all 191 tool schemas to the model on every request. That would be the easiest code to write but with GitHub alone having 86 tools that would be a massive waste of tokens, very slow responses and the model would be confused having so many similar tools all next to each other.

- Making a separate LLM call first just to work out which services/tools we wanted to use. That would work, but it adds an extra LLM round trip and an extra latency.

- Using embeddings and vector search. That deals with indirect wording pretty well, but it requires extra libraries or extra API calls which aren't part of the starter pyproject.toml. 

- Hybrid approach (what I went with): a fairly fast local keyword/service router to pre-load a small set of tools, plus a helper tool called search_tools that the model can call if it wants to search for more tools at a later stage.


### How my router works

On the first request ToolIndex will read all 191 tools from the registry and will build a tiny in-memory index using just the Python library. It will split the tool names, service names and descriptions into lowercase words (it will deal with camelCase and snake_case, will strip out the stop words and simple plurals) and will assign each word an IDF weight so that the rarer the word the more weight it gets.

I also added SERVICE_KEYWORDS map which will map the normal words that people would type to the correct service. So email, mail, inbox, draft and thread will all map to gmail. Meeting, schedule, event, slot and available will all map to googlecalendar. File, folder, spreadsheet and xlsx will all map to googledrive. Channel, dm, conversation and post will all map to slack. Ticket, cycle, sprint and backlog will all map to linear. Repo, pr, pull, commit, branch and workflow will all map to github. Web, online, research and latest will all map to perplexity.

When a user sends a message, select_initial_tools will select up to 10 initial tools rather than 191.

If the message is just a simple greeting of some sort (hi, hello, thanks etc) it will return an empty list and so the model will just reply straight away with no tool calls.

If one or more services match (I cap this at 3 services per turn, essentially a throttling limit), the router will first reserve 2 core tools per matched service. That way the more commonly used tools like GOOGLEDRIVE_FIND_FILE or GMAIL_FETCH_EMAILS aren't bumped out by the rarer tools.

If you have someone say "Delete budget_2025.xlsx from my Drive" then keyword matching would just put the delete-comment and delete-drive tools first, so by reserving the core read tools it will ensure that GOOGLEDRIVE_FIND_FILE is always there to check that the file actually exists.

After having those core tools, it will then split the remaining slots evenly across the matched services and will fill them with keyword scores. The even split will prevent a large service such as GitHub (86 tools) fromall the slots and starving out the smaller services such as Slack (10 tools) and Gmail (20 tools).

If the latest user message is short (like "post it there" or "yes do that") the router will intersperse some of the words from the prior user message.

If no service clearly matches then the router will load one of the basic read tools from each service as a safe starting set.


### Dynamic loading with search_tools

Even with a good initial set of tools a user might ask for a rather obscure GitHub or Calendar tool, or step 1 of the process might point to a different service. So on every turn I will also give the model an internal tool called search_tools(query, service).

When the model invokes search_tools the router will go and search all 191 tools (or just one service if specified), will add up to 6 of the matching tools to the active list (with a total of no more than 20 tools loaded at any one time), and will return the names and short descriptions of those tools. On the next loop iteration the model will then see the full schemas for those tools and be able to call them.

I will not add any search_tools calls to the returned tool_calls log as it's only my internal helper, not one of the 191 workspace tools.


### Making tool schemas smaller

The default tool schemas in main.py are massive as they contain the parameter lists and return descriptions all repeated in the docstring and also have the JSON Schema title fields on every property. When I was at 20 tools per turn, a single Linear prompt was around 36k characters (roughly 9k tokens just for the tool schemas).

So I wrote a little helper to strip out the title key and just pass through the one line tool description rather than the repeated docstring. In conjunction with starting at 10 tools rather than 20, the tool schemas have dropped down to somewhere between 1200 and 2600 tokens per call (about 4x smaller). That makes the calls faster, cheaper and easier for the model to read.


### Why I went with this design

Simple questions get the right tools on the very first LLM call with no need for an extra router step. More complex or cross-service questions still work as the model can pull in the additional tools via search_tools. 

All of it uses plain Python stdlib so there are no extra dependencies that could break in a clean environment.


## Orchestration loop

### Client setup and environment variables

I'm using the standard OpenAI Python SDK with client.chat.completions.create and temperature set to 0. It will pull in the OPENAI_API_KEY (obviously), an optional OPENAI_BASE_URL and an optional OPENAI_MODEL. It will default to gpt-4.1-mini so it plays nicely in standard OpenAI environments.

I also wrote a tiny .env loader in pure Python that will use os.environ.setdefault. That will allow me to load my local settings during testing, whilst ensuring that any real environment variables already set will always take precedence.


### Stopping rule

The loop will run for up to MAX_STEPS = 10 turns. It will stop and return the response as soon as the model returns a text response with no tool calls. If it ever gets to 10 steps without finishing then it will stop safely (without hanging or crashing) and return a short message indicating how many tool calls it did and how many errors it encountered.


### Sequential tool execution

Sometimes the model will ask for more than one tool call in the same turn (e.g. listing the Slack channels and doing a Gmail search at the same time). That saves an LLM round trip. When doing those calls I just go through them one at a time in the order the model requested.

I went with sequential execution as the mock services maintain their state in Python memory within a single process. That avoids any race conditions, state updates are entirely predictable and it's still very fast as each of the local mock calls is less than a millisecond.


### Cleaning arguments and logging tool calls

Before you call a mock tool with spec.invoke you'll drop any key whose value is null if that field already has a non-null default in Pydantic. Models quite often pass null for optional ints and booleans which would otherwise give you a spurious validation error.

Every tool call will be recorded in the tool_calls with name, arguments, result and error. I will convert the Pydantic results into plain JSON-friendly values so that FastAPI can always serialize the response.


### Error handling and recovery

If the tool name doesn't existthe arguments fail Pydantic validation, the JSON arguments are broken, or the mock tool raises an exception

 (e.g. LinearMockError or PerplexityMockError), I will catch the error, will put it in the error field of tool_calls and will send the error text back to the model as the tool output. That way the model can fix its call and try again or can just honestly explain what went wrong.

Whilst testing on an OpenAI compatible provider (Groq) I noticed the model would occasionally attempt to call a non-existent tool (e.g. decode_base64, or a delete file tool that didn't actually exist). The API would then return a 400 error with tool_use_failed. I added a little catch for that error which will simply tell the model what the list of valid tools is and will then retry up to 2 times rather than returning a 500 or going into an infinite loop.


### Decoding Gmail base64 bodies

When I tested the revenue email to Slack flow I saw that the Gmail mock emails have the full body text in base64 in the payload.parts, whereas the snippet field only has the firstsentence. LLMs have a real struggle with base64 decoding and one of them actually went so far as to try and call a fake decode_base64 tool.

To fix that I added a little helper which will decode the base64 text/plain parts into a decodedText field when passing the result to the model. The raw, unaltered result from the mock tool is still what gets logged in tool_calls.


### Handling ambiguity, read lookups, and missing items

In the system prompt, I keep the rules simple and practical:

- For general 'what conversations do I have in Slack?' type questions, just answer directly from the workspace tool (no need to ask who the user is).

- For read-only lookups such as open GitHub pull requests, try a search or a list in the workspace prior to asking the user for a repo name.

- If you have a write action that's missing a key piece of information (e.g. "Schedule a 30 minute meeting with everyone on the project next week" with no indication of which project) then simply ask a short clarifying question rather than make up the event and get it wrong.


- If a resource is missing (e.g. deleting budget_2025.xlsx from Drive) then check that the file actually exists first. If it doesn't exist (or if there's no delete file tool) then just be clear that the file is not there and don't pretend it's been deleted.
- For Gmail searches pass a useful max_results (e.g. 10 or 20) as the default in the mock is 1.
- Don't go making the same search call with slight variations in the wording once a broad listing has already returned everything.


## Things I caught while testing

Testing end-to-end against real prompts caught a few useful bugs right away:

- On "What conversations do I have in Slack?" the model initially asked me for my Slack username rather than just listing the conversations that the tool returned. That was fixed by tightening the prompt down to a single call.

- On the revenue email to Slack prompt the model went and tried to call a fake decode_base64 tool as a result of the base64 email body. The fix was to add in decodedText and it now posts the full summary to the leadership-private channel (C002) in 3 calls.

- On "Delete budget_2025.xlsx from my Drive" the router originally omitted GOOGLEDRIVE_FIND_FILE in favor of delete-comment and delete-drive tools and the model got into a retry loop attempting to call a delete-file tool that doesn't exist in the mock catalog. Reserving the core read tools and capping tool_use_failed retries at 2 sorted that out so it now makes a single call to Drive to check and truthfully reports the file isn't there.

- On Linear and Perplexity prompts the model would hit an invalid state/recency filter on the first go, get the error back cleanly, fix its arguments and complete the answer correctly.


## What I would do with another 8 hours

- I will build a much larger automated eval suite with a few scenarios covering every service, cross service chains, multi-turn chats, missing items and ambiguous prompts. Each of those would make a POST /reset, check the assistant's reply, check the tool_calls and then check the end state in GET /state.

- I will add a confirmation step for high impact actions like sending out emails to people outside the org, deleting data, clearing a calendar, merging a PR etc so that the agent confirms before it actually does the thing.

- Replace the simple character-length truncation for large tool outputs with smarter field trimming (keeping subjects, senders, IDs, titles, and statuses instead of slicing JSON mid-field), and run the full eval suite directly against gpt-4.1-mini to tune the prompt and routing thresholds on the exact target model.
