const fs = require("fs");
const path = require("path");
const ExifReader = require("exifreader");
const { createObjectCsvWriter } = require("csv-writer");
const canvas = require("canvas");
const winston = require("winston");

// Geocoding resource
const geocoder = require("local-reverse-geocoder");

// Load TensorFlow and face-api using standard CommonJS paths
const tf = require("@tensorflow/tfjs");
const tfwasm = require("@tensorflow/tfjs-backend-wasm");
const faceapi = require("@vladmandic/face-api/dist/face-api.node-wasm.js");

// Configure Winston Logger
const logger = winston.createLogger({
  level: "info",
  format: winston.format.combine(
    winston.format.timestamp({ format: "YYYY-MM-DD HH:mm:ss" }),
    winston.format.printf(({ timestamp, level, message }) => {
      return `[${timestamp}] [${level.toUpperCase()}]: ${message}`;
    })
  ),
  transports: [
    new winston.transports.File({ filename: "audit_run.log" }),
    new winston.transports.File({ filename: "errors.log", level: "error" }),
    new winston.transports.Console({
      format: winston.format.combine(
        winston.format.colorize(),
        winston.format.printf(({ timestamp, level, message }) => {
          return `[${timestamp}] [${level}]: ${message}`;
        })
      )
    })
  ]
});

// --- CONFIGURATION ---
const MODELS_DIR = "./models";
const LABELED_IMAGES_DIR = "./labeled_images";

// Accept target directory and optional search person as command line parameters
const TARGET_DIR = process.argv[2] || "../Europe_2016";
const SEARCH_PERSON = process.argv[3] || null;

const TARGET_FOLDERS = [
  "../target_images",
  "C:/Users/YourName/Pictures/Holiday2025",
  "D:/Backup/External_Drive/Photos",
];

const UNKNOWN_FACES_DIR = "./unknown_extracted_faces";

// Dynamically set the output CSV filename based on target directory and optional search person
const folderBasename = path.basename(path.resolve(TARGET_DIR)) || "image_audit_summary";
const searchSuffix = SEARCH_PERSON ? `_search_${SEARCH_PERSON}` : "";
const OUTPUT_CSV = `${folderBasename}${searchSuffix}.csv`;

const DISTANCE_THRESHOLD = 0.6;
const CONCURRENCY_LIMIT = 3;

// Patch the environment for Node.js
const { Canvas, Image, ImageData } = canvas;
faceapi.env.monkeyPatch({ Canvas, Image, ImageData });

// Initialize CSV Writer
const csvWriter = createObjectCsvWriter({
  path: OUTPUT_CSV,
  header: [
    { id: "path", title: "Original Location" },
    { id: "fileName", title: "File Name" },
    { id: "people", title: "Detected People" },
    { id: "date", title: "Capture Date" },
    { id: "camera", title: "Camera" },
    { id: "location", title: "Location (Lat, Long)" },
    { id: "city", title: "City" }, // NEW COLUMN
    { id: "country", title: "Country" }, // NEW COLUMN
  ],
});

function lookupLocation(latitudeInput, longitudeInput) {
  logger.info(
    `Looking up location for GPS: ${latitudeInput.description || latitudeInput}, ${longitudeInput.description || longitudeInput}`
  );

  return new Promise((resolve) => {
    if (!latitudeInput || !longitudeInput)
      return resolve({ city: "None", country: "None" });

    try {
      // Smart parser that handles BOTH decimal numbers and DMS strings
      const parseCoordinate = (input) => {
        if (!input) return null;

        // Extract description text if it's an object, otherwise use as string
        const str = String(input.description || input).trim();

        // If it's already a single clean decimal number (e.g. "48.8632998")
        if (!str.includes(",")) {
          const parsed = parseFloat(str);
          return isNaN(parsed) ? null : parsed;
        }

        // Fallback for Degrees, Minutes, Seconds split formats (e.g. "48, 51, 23.4")
        const parts = str.split(",").map((p) => parseFloat(p.trim()));
        if (parts.length !== 3 || parts.some(isNaN)) return null;

        return parts[0] + parts[1] / 60 + parts[2] / 3600;
      };

      // Grab raw values directly out of your ExifReader payloads
      // We pass the full object properties to inspect them cleanly
      const lat = parseCoordinate(latitudeInput);
      const lon = parseCoordinate(longitudeInput);

      logger.info(`Parsed coordinates: ${lat}, ${lon}`);

      if (lat === null || lon === null)
        return resolve({ city: "None", country: "None" });

      const point = { latitude: lat, longitude: lon };
      geocoder.lookUp(point, 1, (err, res) => {
        if (err || !res || res.length === 0) {
          return resolve({ city: "None", country: "None" });
        }

        try {
          // Flatten out any nested array wrappers that local-reverse-geocoder generates
          let match = res;
          if (Array.isArray(match)) match = match[0];
          if (Array.isArray(match)) match = match[0];

          // Double-check we successfully reached the object data properties
          if (match && (match.name || match.countryCode)) {
            resolve({
              city: match.name || "None",
              country: match.countryCode || "None",
            });
          } else {
            resolve({ city: "None", country: "None" });
          }
        } catch (parseErr) {
          resolve({ city: "None", country: "None" });
        }
      });
    } catch (globalGeoErr) {
      resolve({ city: "None", country: "None" });
    }
  });
}
// Phase 1: Load AI Models
async function initModels() {
  logger.info("Loading AI Models natively from local disk...");
  try {
    await faceapi.nets.ssdMobilenetv1.loadFromDisk(MODELS_DIR);
    await faceapi.nets.faceLandmark68Net.loadFromDisk(MODELS_DIR);
    await faceapi.nets.faceRecognitionNet.loadFromDisk(MODELS_DIR);
    logger.info("All models loaded successfully.");
  } catch (err) {
    logger.error(`Failed to read model files: ${err.message}`);
    throw new Error(`Failed to read model files: ${err.message}`);
  }
}

// Phase 2: Train Reference Data from folders
async function trainReferenceData() {
  if (!fs.existsSync(LABELED_IMAGES_DIR)) {
    fs.mkdirSync(LABELED_IMAGES_DIR);
    logger.warn(
      `Created ${LABELED_IMAGES_DIR}. Please add subfolders of people.`
    );
    return null;
  }

  const labels = fs.readdirSync(LABELED_IMAGES_DIR).filter((file) => {
    return fs.statSync(path.join(LABELED_IMAGES_DIR, file)).isDirectory();
  });

  if (labels.length === 0) {
    logger.warn(
      'No labeled folders found. Moving forward with "Unknown" tags only.'
    );
    return null;
  }

  logger.info(
    `Found ${labels.length} identities. Generating descriptors...`
  );
  const validDescriptors = [];

  for (const label of labels) {
    const labelPath = path.join(LABELED_IMAGES_DIR, label);
    const files = fs
      .readdirSync(labelPath)
      .filter((f) => /\.(jpg|jpeg|png)$/i.test(f));
    const descriptions = [];

    for (const file of files) {
      try {
        const imgPath = path.join(labelPath, file);
        const img = await canvas.loadImage(imgPath);
        const detections = await faceapi
          .detectSingleFace(img)
          .withFaceLandmarks()
          .withFaceDescriptor();

        if (detections) {
          descriptions.push(detections.descriptor);
        } else {
          logger.warn(
            `No face found in training image: ${label}/${file}`
          );
        }
      } catch (err) {
        logger.error(
          `Error processing training image ${file}: ${err.message}`
        );
      }
    }

    if (descriptions.length > 0) {
      validDescriptors.push(
        new faceapi.LabeledFaceDescriptors(label, descriptions),
      );
    }
  }

  return validDescriptors.length > 0
    ? new faceapi.FaceMatcher(validDescriptors, DISTANCE_THRESHOLD)
    : null;
}

// Phase 3 & 4: Process Single Image (With Unknown Face Extraction)
async function processImage(filePath, faceMatcher) {
  const result = {
    path: path.resolve(filePath),
    fileName: path.basename(filePath),
    people: "None",
    date: "None",
    camera: "None",
    location: "None",
  };

  try {
    const buffer = fs.readFileSync(filePath);

    let exifData = null;
    try {
      exifData = await ExifReader.load(buffer);
    } catch (exifErr) { }

    let img = null;
    try {
      img = await canvas.loadImage(buffer);
    } catch (imgErr) {
      logger.error(`Unreadable image format for: ${filePath}`);
    }

    // Parse Metadata safely
    if (exifData) {
      result.date = exifData["DateTimeOriginal"]?.description || "None";
      const make = exifData["Make"]?.description || "";
      const model = exifData["Model"]?.description || "";
      result.camera = make || model ? `${make} ${model}`.trim() : "None";

      if (exifData["GPSLatitude"] && exifData["GPSLongitude"]) {
        result.location = `${exifData["GPSLatitude"].description}, ${exifData["GPSLongitude"].description}`;

        const geoName = await lookupLocation(
          exifData["GPSLatitude"],
          exifData["GPSLongitude"],
        );
        logger.info(
          `Geocoding result for ${path.basename(filePath)}: City=${geoName.city}, Country=${geoName.country}`
        );

        result.city = geoName.city;
        result.country = geoName.country;
      } else {
        result.city = "None";
        result.country = "None";
      }
    }

    if (img) {
      const detections = await faceapi
        .detectAllFaces(img)
        .withFaceLandmarks()
        .withFaceDescriptors();

      if (detections && detections.length > 0) {
        const names = [];

        for (let i = 0; i < detections.length; i++) {
          const d = detections[i];
          let label = "Unknown";

          if (faceMatcher) {
            const match = faceMatcher.findBestMatch(d.descriptor);
            label = match.label;
            logger.info(`Face match in ${result.fileName}: "${label}" (distance: ${match.distance.toFixed(4)}, threshold: ${DISTANCE_THRESHOLD})`);
          } else {
            logger.info(`Face detected in ${result.fileName}, but no FaceMatcher model/training loaded.`);
          }

          names.push(label);

          // --- CROP & SAVE UNKNOWN FACES ---
          if (label === "unknown") {
            logger.warn(`UNKNOWN face encountered in ${result.fileName}!`);
            try {
              // Ensure the extraction folder exists
              if (!fs.existsSync(UNKNOWN_FACES_DIR)) {
                logger.info(`Creating unknown faces directory: ${UNKNOWN_FACES_DIR}`);
                fs.mkdirSync(UNKNOWN_FACES_DIR, { recursive: true });
              }

              // Get face bounding box coordinates
              const { x, y, width, height } = d.detection.box;

              // Add a 20% padding margin around the face so it looks nice
              const padX = width * 0.2;
              const padY = height * 0.2;

              const cropX = Math.max(0, x - padX);
              const cropY = Math.max(0, y - padY);
              const cropW = Math.min(img.width - cropX, width + padX * 2);
              const cropH = Math.min(img.height - cropY, height + padY * 2);

              // Create a small thumbnail canvas
              const faceCanvas = canvas.createCanvas(cropW, cropH);
              const ctx = faceCanvas.getContext("2d");

              // Draw the cropped face region onto the thumbnail canvas
              ctx.drawImage(
                img,
                cropX,
                cropY,
                cropW,
                cropH,
                0,
                0,
                cropW,
                cropH,
              );

              // Save thumbnail to disk with a unique timestamped name
              const timestamp = Date.now() + Math.floor(Math.random() * 1000);
              const outName = `unknown_${timestamp}_face_${i}.jpg`;
              const outPath = path.join(UNKNOWN_FACES_DIR, outName);

              const outStream = fs.createWriteStream(outPath);
              const stream = faceCanvas.createJPEGStream({ quality: 0.95 });
              stream.pipe(outStream);
            } catch (cropErr) {
              logger.error(
                `Failed to crop face from ${result.fileName}: ${cropErr.message}`
              );
            }
          }
        }
        result.people = [...new Set(names)].join(", ");
      }
    }
  } catch (err) {
    logger.error(`Failed processing ${filePath}: ${err.message}`);
    result.people = "Processing Error";
  }

  return result;
}

// Main Runner
async function run() {
  logger.info("Initializing WebAssembly (WASM) Backend...");

  // Use tfwasm to set the file path instead of tf
  tfwasm.setWasmPaths(
    path.join(
      __dirname,
      "node_modules",
      "@tensorflow/tfjs-backend-wasm",
      "dist",
    ) + path.sep,
  );

  await tf.setBackend("wasm");
  await tf.ready();

  await initModels();
  const faceMatcher = await trainReferenceData();

  // Initialize the geocoder database
  logger.info("Loading offline city database maps...");
  await new Promise((resolve) => geocoder.init({
    load: {
      admin1: false,
      admin2: false,
      admin3And4: false,
      alternateNames: false
    }
  }, resolve));

  // Use a dynamic import for globby since it is pure ESM
  const { globby } = await import("globby");

  logger.info(`Scanning ${TARGET_DIR} for images...`);
  const normalizedTarget = TARGET_DIR.replace(/\\/g, "/");
  const images = await globby([`${normalizedTarget}/**/*.{jpg,jpeg,png}`]);
  logger.info(`Found ${images.length} images to audit.`);

  if (images.length === 0) return;

  // Use a dynamic import for p-limit
  const { default: pLimit } = await import("p-limit");
  const limit = pLimit(CONCURRENCY_LIMIT);
  let count = 0;

  const tasks = images.map((filePath) => {
    return limit(async () => {
      logger.info(`Starting sweep of file: ${path.basename(filePath)}`);
      const startTime = Date.now();
      const record = await processImage(filePath, faceMatcher);
      count++;
      const duration = ((Date.now() - startTime) / 1000).toFixed(2);
      logger.info(`[${count}/${images.length}] Swept: ${record.fileName} in ${duration}s (Identities: ${record.people})`);
      return record;
    });
  });

  let finalResults = await Promise.all(tasks);

  if (SEARCH_PERSON) {
    logger.info(`[Search] Filtering results for person containing: "${SEARCH_PERSON}"`);
    const searchLower = SEARCH_PERSON.toLowerCase();
    const collageDir = path.join(__dirname, `collage_${SEARCH_PERSON}`);

    // Create collage folder sequentially before copying
    if (!fs.existsSync(collageDir)) {
      fs.mkdirSync(collageDir, { recursive: true });
      logger.info(`[Search] Created collage directory: ${collageDir}`);
    }

    finalResults = finalResults.filter((record) => {
      if (!record.people || record.people === "None" || record.people === "Processing Error") {
        return false;
      }
      
      const detectedNames = record.people.split(",").map(name => name.trim().toLowerCase());
      const hasMatch = detectedNames.some(name => name.includes(searchLower));

      if (hasMatch) {
        try {
          const destPath = path.join(collageDir, record.fileName);
          fs.copyFileSync(record.path, destPath);
          logger.info(`[Collage] Copied ${record.fileName} to ${collageDir}`);
        } catch (copyErr) {
          logger.error(`[Collage] Failed to copy ${record.fileName}: ${copyErr.message}`);
        }
        return true;
      }
      return false;
    });

    logger.info(`[Search] Filtered audit results down to ${finalResults.length} records matching "${SEARCH_PERSON}"`);
  }

  logger.info("Writing results to data stream...");
  await csvWriter.writeRecords(finalResults);
  logger.info(`Complete! Audit saved cleanly to ${OUTPUT_CSV}`);
}

run().catch((err) => logger.error(`Fatal Runtime Error: ${err.message}`));
