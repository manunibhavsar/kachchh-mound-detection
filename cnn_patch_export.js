// =====================================================================
// Kachchh mound detection: CNN patch export
// Builds the 13-band Sentinel-1/2 composite and exports 33x33-pixel
// patches around known Harappan sites (positives) and WorldCover-
// stratified background points (negatives) as TFRecord for the CNN.
// =====================================================================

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

var s1_asc = s1.filter(ee.Filter.eq('orbitProperties_pass', 'ASCENDING'))
  .select('VV', 'VH').median();
var s1_desc = s1.filter(ee.Filter.eq('orbitProperties_pass', 'DESCENDING'))
  .select('VV', 'VH').median();
var s1_composite = s1_asc.addBands(s1_desc).clip(geometry);

// ---- Sentinel-2 optical ----
var s2 = ee.ImageCollection('COPERNICUS/S2_HARMONIZED')
  .filterBounds(geometry)
  .filterDate('2015-06-01', '2020-12-31')
  .filter(ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE', 20));

var s2_composite = s2
  .select(['B2', 'B3', 'B4', 'B5', 'B6', 'B7', 'B8A', 'B11', 'B12'])
  .median().clip(geometry);

// ---- 13-band composite ----
var composite = s1_composite.addBands(s2_composite);
print('Composite bands:', composite.bandNames());

// ---- Landcover for stratified negatives ----
var worldcover = ee.Image('ESA/WorldCover/v200/2021').select('Map').clip(geometry);

// ---- 9 known mound sites ----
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

// =====================================================================
// PATCH EXPORT FOR CNN
// =====================================================================

var KERNEL_SIZE = 32;     // radius 16 -> 33x33 px = 330m, holds a whole mound + context
var SCALE = 10;
var POS_PER_SITE = 30;    // points inside each mound buffer
var SEED = 42;

// neighbourhood array: each pixel becomes a 33x33 grid of its surroundings
var kernel = ee.Kernel.square({radius: KERNEL_SIZE / 2, units: 'pixels'});
var arrays = composite.neighborhoodToArray(kernel);

// POSITIVES: many points inside each site buffer, each tagged with site name
var moundBuffers = moundPoints.map(function(f) { return f.buffer(250); });
var posPoints = moundBuffers.map(function(f) {
  var pts = ee.FeatureCollection.randomPoints({
    region: f.geometry(), points: POS_PER_SITE, seed: SEED
  });
  var siteName = f.get('name');
  return pts.map(function(p) { return p.set({'class': 1, 'site': siteName}); });
}).flatten();
print('Positive patch points:', posPoints.size());

// NEGATIVES: same stratified WorldCover sampling as the RF
var negStratified = worldcover.stratifiedSample({
  numPoints: 40, classBand: 'Map', region: geometry,
  scale: 100, seed: SEED, geometries: true
});
var negPoints = negStratified.map(function(f) {
  return f.set({'class': 0, 'site': 'NEG'});
});
print('Negative patch points:', negPoints.size());

var allPoints = posPoints.merge(negPoints);

// sample the 33x33x13 stack at every point
var patchSamples = arrays.sampleRegions({
  collection: allPoints,
  properties: ['class', 'site'],
  scale: SCALE,
  tileScale: 16
});

// export to Drive as TFRecord
Export.table.toDrive({
  collection: patchSamples,
  description: 'kachchh_cnn_patches_32',
  folder: 'GEE_exports',
  fileFormat: 'TFRecord',
  selectors: ['VV', 'VH', 'VV_1', 'VH_1',
              'B2', 'B3', 'B4', 'B5', 'B6', 'B7', 'B8A', 'B11', 'B12',
              'class', 'site']
});
