const fs = require('fs');
const path = require('path');
const ExifReader = require('exifreader');
const { createObjectCsvWriter } = require('csv-writer');
const canvas = require('canvas');

// Load TensorFlow and face-api using standard CommonJS paths
const tf = require('@tensorflow/tfjs');
const tfwasm = require('@tensorflow/tfjs-backend-wasm');
const faceapi = require('@vladmandic/face-api/dist/face-api.node-wasm.js');

// --- CONFIGURATION ---
const MODELS_DIR = './models';
const LABELED_IMAGES_DIR = './labeled_images';
const TARGET_DIR = '../target_images';
const UNKNOWN_FACES_DIR = './unknown_extracted_faces'; 

const OUTPUT_CSV = 'image_audit_summary.csv';
const DISTANCE_THRESHOLD = 0.6; 
const CONCURRENCY_LIMIT = 3;    

// Patch the environment for Node.js
const { Canvas, Image, ImageData } = canvas;
faceapi.env.monkeyPatch({ Canvas, Image, ImageData });

// Initialize CSV Writer
const csvWriter = createObjectCsvWriter({
    path: OUTPUT_CSV,
    header: [
        { id: 'path', title: 'Original Location' },
        { id: 'fileName', title: 'File Name' },
        { id: 'people', title: 'Detected People' },
        { id: 'date', title: 'Capture Date' },
        { id: 'camera', title: 'Camera' },
        { id: 'location', title: 'Location (Lat, Long)' }
    ]
});

// Phase 1: Load AI Models
async function initModels() {
    console.log('[+] Loading AI Models natively from local disk...');
    try {
        await faceapi.nets.ssdMobilenetv1.loadFromDisk(MODELS_DIR);
        // CHANGE 64 TO 68 HERE:
        await faceapi.nets.faceLandmark68Net.loadFromDisk(MODELS_DIR);
        await faceapi.nets.faceRecognitionNet.loadFromDisk(MODELS_DIR);
        console.log('[+] All models loaded successfully.');
    } catch (err) {
        throw new Error(`Failed to read model files: ${err.message}`);
    }
}

// Phase 2: Train Reference Data from folders
async function trainReferenceData() {
    if (!fs.existsSync(LABELED_IMAGES_DIR)) {
        fs.mkdirSync(LABELED_IMAGES_DIR);
        console.log(`[!] Created ${LABELED_IMAGES_DIR}. Please add subfolders of people.`);
        return null;
    }

    const labels = fs.readdirSync(LABELED_IMAGES_DIR).filter(file => {
        return fs.statSync(path.join(LABELED_IMAGES_DIR, file)).isDirectory();
    });

    if (labels.length === 0) {
        console.log('[!] No labeled folders found. Moving forward with "Unknown" tags only.');
        return null;
    }

    console.log(`[+] Found ${labels.length} identities. Generating descriptors...`);
    const validDescriptors = [];

    for (const label of labels) {
        const labelPath = path.join(LABELED_IMAGES_DIR, label);
        const files = fs.readdirSync(labelPath).filter(f => /\.(jpg|jpeg|png)$/i.test(f));
        const descriptions = [];

        for (const file of files) {
            try {
                const imgPath = path.join(labelPath, file);
                const img = await canvas.loadImage(imgPath);
                const detections = await faceapi.detectSingleFace(img).withFaceLandmarks().withFaceDescriptor();
                
                if (detections) {
                    descriptions.push(detections.descriptor);
                } else {
                    console.log(`  [!] Warning: No face found in training image: ${label}/${file}`);
                }
            } catch (err) {
                console.error(`  [!] Error processing training image ${file}:`, err.message);
            }
        }

        if (descriptions.length > 0) {
            validDescriptors.push(new faceapi.LabeledFaceDescriptors(label, descriptions));
        }
    }

    return validDescriptors.length > 0 ? new faceapi.FaceMatcher(validDescriptors, DISTANCE_THRESHOLD) : null;
}

// Phase 3 & 4: Process Single Image
async function processImage(filePath, faceMatcher) {
    const result = {
        path: path.resolve(filePath),
        fileName: path.basename(filePath),
        people: 'None',
        date: 'None',
        camera: 'None',
        location: 'None'
    };

    try {
        const buffer = fs.readFileSync(filePath);

        // Safe metadata load wrapper to prevent unhandled promise issues
        let exifData = null;
        try {
            exifData = await ExifReader.load(buffer);
        } catch (exifErr) {
            // Silently fail if EXIF data is corrupted or missing
        }

        // Load image into canvas
        let img = null;
        try {
            img = await canvas.loadImage(buffer);
        } catch (imgErr) {
            console.error(`  [!] Unreadable image format for: ${filePath}`);
        }

        // Parse Metadata safely
        if (exifData) {
            result.date = exifData['DateTimeOriginal']?.description || 'None';
            const make = exifData['Make']?.description || '';
            const model = exifData['Model']?.description || '';
            result.camera = make || model ? `${make} ${model}`.trim() : 'None';

            if (exifData['GPSLatitude'] && exifData['GPSLongitude']) {
                result.location = `${exifData['GPSLatitude'].description}, ${exifData['GPSLongitude'].description}`;
            }
        }

        // Run Face Analysis
        if (img) {
            const detections = await faceapi.detectAllFaces(img).withFaceLandmarks().withFaceDescriptors();

            if (detections && detections.length > 0) {
                const names = detections.map(d => {
                    if (!faceMatcher) return 'Unknown';
                    const match = faceMatcher.findBestMatch(d.descriptor);
                    return match.label;
                });
                result.people = [...new Set(names)].join(', ');
            }
        }

    } catch (err) {
        console.error(`[!] Failed processing ${filePath}:`, err.message);
        result.people = 'Processing Error';
    }

    return result;
}
 
// Main Runner
async function run() {
    console.log('[+] Initializing WebAssembly (WASM) Backend...');
    
	// Use tfwasm to set the file path instead of tf
    tfwasm.setWasmPaths(path.join(__dirname, 'node_modules', '@tensorflow/tfjs-backend-wasm', 'dist') + path.sep);
        
    await tf.setBackend('wasm');
    await tf.ready();

    await initModels();
    const faceMatcher = await trainReferenceData();

    // Use a dynamic import for globby since it is pure ESM
    const { globby } = await import('globby');

    console.log(`\n[+] Scanning ${TARGET_DIR} for images...`);
    const images = await globby([`${TARGET_DIR}/**/*.{jpg,jpeg,png}`]);
    console.log(`[+] Found ${images.length} images to audit.`);

    if (images.length === 0) return;

    // Use a dynamic import for p-limit
    const { default: pLimit } = await import('p-limit');
    const limit = pLimit(CONCURRENCY_LIMIT);
    let count = 0;

    const tasks = images.map(filePath => {
        return limit(async () => {
            const record = await processImage(filePath, faceMatcher);
            count++;
            console.log(`[${count}/${images.length}] Swept: ${record.fileName}`);
            return record;
        });
    });

    const finalResults = await Promise.all(tasks);

    console.log('\n[+] Writing results to data stream...');
    await csvWriter.writeRecords(finalResults);
    console.log(`[+] Complete! Audit saved cleanly to ${OUTPUT_CSV}`);
}

run().catch(err => console.error('[!] Fatal Runtime Error:', err));
