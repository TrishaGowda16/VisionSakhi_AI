# Connecting Phase 1 to the chatbot

The Phase 1 source code was not available when this was written, so the link below has not been tested inside Phase 1.
The chatbot side is tested (`test_details_from_phase_1`).

Both apps run at the same time: Phase 1 on port 5000, Phase 2 on port 5001.

Add one link to the Phase 1 page that shows the result:

```html
<a href="http://127.0.0.1:5001/?grade={{ dr_grade }}&edema={{ edema_grade }}" target="_blank">
  Ask the chatbot about this result
</a>
```

Change `dr_grade` and `edema_grade` to the names that your Phase 1 template uses. They must be numbers, not text such as "Severe".

| Detail | Allowed values |
|---|---|
| `grade` | 0 to 4 |
| `edema` | 0 to 2 |
| `image` | `clear` or `blurred` (only if the user has checked the image) |

Try it without Phase 1: http://127.0.0.1:5001/?grade=3&edema=1

Check that edema 0, 1 and 2 mean the same in Phase 1 and in `knowledge_base.py`.

No patient name is sent, the Phase 1 database is not opened, and no model file is touched.
