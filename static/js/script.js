
document.addEventListener("DOMContentLoaded", function () {
    const imageInput = document.getElementById("retinal_image");
    const fileName = document.getElementById("file-name");
    const dropZone = document.getElementById("drop-zone");
    const uploadForm = document.getElementById("upload-form");
    const analyzeButton = document.getElementById("analyze-btn");
    const processingNote = document.getElementById("processing-note");

    if (!imageInput || !fileName) return;

    function showSelectedFile(file) {
        if (!file) {
            fileName.textContent = "No image selected yet";
            return;
        }

        fileName.textContent = "✓ Selected: " + file.name;
    }

    imageInput.addEventListener("change", function () {
        showSelectedFile(this.files[0]);
    });

    // Drag and drop interactions
    if (dropZone) {
        ["dragenter", "dragover"].forEach(function (eventName) {
            dropZone.addEventListener(eventName, function (event) {
                event.preventDefault();
                event.stopPropagation();
                dropZone.classList.add("drag-over");
            });
        });

        ["dragleave", "drop"].forEach(function (eventName) {
            dropZone.addEventListener(eventName, function (event) {
                event.preventDefault();
                event.stopPropagation();
                dropZone.classList.remove("drag-over");
            });
        });

        dropZone.addEventListener("drop", function (event) {
            const files = event.dataTransfer.files;

            if (!files.length) return;

            const file = files[0];
            const validTypes = ["image/jpeg", "image/png"];

            if (!validTypes.includes(file.type)) {
                fileName.textContent = "Please select a JPG, JPEG or PNG image.";
                imageInput.value = "";
                return;
            }

            if (file.size > 10 * 1024 * 1024) {
                fileName.textContent = "Image exceeds the 10 MB limit.";
                imageInput.value = "";
                return;
            }

            const dataTransfer = new DataTransfer();
            dataTransfer.items.add(file);
            imageInput.files = dataTransfer.files;

            showSelectedFile(file);
        });
    }

    // Loading state during form submission
    if (uploadForm && analyzeButton) {
        uploadForm.addEventListener("submit", function (event) {
            if (!imageInput.files.length) {
                event.preventDefault();
                fileName.textContent = "Please select a retinal image first.";
                return;
            }

            analyzeButton.disabled = true;

            const buttonText = analyzeButton.querySelector(".button-text");

            if (buttonText) {
                buttonText.textContent = "Analyzing retinal image...";
            }

            if (processingNote) {
                processingNote.textContent =
                    "Please wait while the AI models process your image.";
            }
        });
    }
});
