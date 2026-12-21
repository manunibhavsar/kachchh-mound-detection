var geometry = ee.Geometry.Rectangle([68.5, 23.0, 71.0, 24.2]);
Map.centerObject(geometry, 8);
Map.addLayer(geometry, {color: 'red'}, 'Study area');

// ---- Sentinel-1 radar ----
var s1 = ee.ImageCollection('COPERNICUS/S1_GRD')
  .filterBounds(geometry)
  .filterDate('2014-01-01', '2020-12-31')
  .filter(ee.Filter.eq('instrumentMode', 'IW'))
  .filter(ee.Filter.listContains('transmitterReceiverPolarisation', 'VV'))
  .filter(ee.Filter.listContains('transmitterReceiverPolarisation', 'VH'));

print('Number of S1 images:', s1.size());

// ---- Split by orbit, build 4-band SAR composite ----
var s1_asc = s1
  .filter(ee.Filter.eq('orbitProperties_pass', 'ASCENDING'))
  .select('VV', 'VH')
  .median();

var s1_desc = s1
  .filter(ee.Filter.eq('orbitProperties_pass', 'DESCENDING'))
  .select('VV', 'VH')
  .median();

var s1_composite = s1_asc.addBands(s1_desc).clip(geometry);

Map.addLayer(s1_composite, {bands: ['VV'], min: -20, max: 0}, 'SAR VV ascending');

// ---- Sentinel-2 optical ----
var s2 = ee.ImageCollection('COPERNICUS/S2_HARMONIZED')
  .filterBounds(geometry)
  .filterDate('2015-06-01', '2020-12-31')
  .filter(ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE', 20));

print('Number of S2 images:', s2.size());

var s2_composite = s2
  .select(['B2', 'B3', 'B4', 'B5', 'B6', 'B7', 'B8A', 'B11', 'B12'])
  .median()
  .clip(geometry);

Map.addLayer(s2_composite, {bands: ['B4', 'B3', 'B2'], min: 0, max: 3000}, 'S2 true colour');

// ---- 13-band composite: 4 SAR + 9 optical ----
var composite = s1_composite.addBands(s2_composite);

print('Composite bands:', composite.bandNames());

// ---- Training data ----

// ---- Landcover for stratified negatives ----
var worldcover = ee.Image('ESA/WorldCover/v200/2021').select('Map').clip(geometry);

// ---- 9 known mound sites (class 1) ----
var moundPoints = ee.FeatureCollection([
  ee.Feature(ee.Geometry.Point([70.2131, 23.8881]), {name: 'Dholavira'}),
  ee.Feature(ee.Geometry.Point([70.8408, 23.6303]), {name: 'Surkotada'}),
  ee.Feature(ee.Geometry.Point([70.8633, 23.4178]), {name: 'Kanmer'}),
  ee.Feature(ee.Geometry.Point([70.6775, 23.2375]), {name: 'Shikarpur'}),
  ee.Feature(ee.Geometry.Point([69.0219, 23.1103]), {name: 'Khirasara'}),
  ee.Feature(ee.Geometry.Point([69.4167, 23.3333]), {name: 'KotadaBhadli'}),
  ee.Feature(ee.Geometry.Point([69.77,   23.97  ]), {name: 'JuniKuran'}),
  ee.Feature(ee.Geometry.Point([70.3167, 23.70  ]), {name: 'Desalpar'}),
  ee.Feature(ee.Geometry.Point([70.6333, 23.5333]), {name: 'Pabumath'})
]);

var moundPolys = moundPoints.map(function(f) {
  return f.buffer(250).set('class', 1);
});

// ---- Stratified negatives: equal samples per landcover class ----
var stratified = worldcover.stratifiedSample({
  numPoints: 40,
  classBand: 'Map',
  region: geometry,
  scale: 100,
  seed: 42,
  geometries: true
});

var notMound = stratified.map(function(f) {
  return f.buffer(100).set('class', 0);
});

var training = moundPolys.merge(notMound);
print('Training features:', training.size());

// ---- Sample composite ----
var samples = composite.sampleRegions({
  collection: training,
  properties: ['class'],
  scale: 10,
  tileScale: 4
});

var withRandom = samples.randomColumn('rand', 42);
var trainSet = withRandom.filter(ee.Filter.lt('rand', 0.7));
var testSet  = withRandom.filter(ee.Filter.gte('rand', 0.7));

print('Train pixels:', trainSet.size());
print('Test pixels:', testSet.size());

// ---- RF in probability mode ----
var rf = ee.Classifier.smileRandomForest(128)
  .setOutputMode('PROBABILITY')
  .train({
    features: trainSet,
    classProperty: 'class',
    inputProperties: composite.bandNames()
  });

var probability = composite.classify(rf);

// ---- Display thresholded at 0.55, following Orengo ----
Map.addLayer(probability, {min: 0.55, max: 1, palette: ['black', 'yellow', 'red']}, 'Mound probability');

// ---- Accuracy ----
var rfClass = ee.Classifier.smileRandomForest(128)
  .train({
    features: trainSet,
    classProperty: 'class',
    inputProperties: composite.bandNames()
  });

var validated = testSet.classify(rfClass);
var cm = validated.errorMatrix('class', 'classification');

print('Confusion matrix:', cm);
print('Overall accuracy:', cm.accuracy());
print('Kappa:', cm.kappa());
print('Producers accuracy:', cm.producersAccuracy());
print('Consumers accuracy:', cm.consumersAccuracy());

Export.image.toDrive({
  image: probability,
  description: 'kachchh_mound_probability_rf128',
  folder: 'GEE_exports',
  region: geometry,
  scale: 10,
  maxPixels: 1e13
});
