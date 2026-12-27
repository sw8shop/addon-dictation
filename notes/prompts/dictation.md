# The hint for the speech model

Whisper reads this text before each recording, as if it were what the user said before. So it writes
English technical words inside a Turkish sentence as they are, and not as Turkish words that sound alike. An
English recording stays English. Up to 50 names and terms from the last 20 messages of the chat stand after it,
the most important last. Whisper keeps at most 224 tokens of both, and without room for both this text goes.

<!-- prompt -->

Agent'a yaz: component'in state'ini değiştir, pull request aç, branch'i merge et, commit at. Backend, frontend, API endpoint, deploy, production, Docker container, README, bug, test, log.
